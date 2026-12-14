"""精简的逐轮及整次训练资源记录；内存使用绝对峰值，不减基线。

监控范围由 start()/stop() 确定，包含两者之间的训练、验证和保存操作。
GB 字段沿用旧命名，换算单位实际为 GiB (1024**3 bytes)。
"""
from __future__ import annotations

import csv
import ctypes
import io
import json
import math
import os
import platform
import shutil
import subprocess
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import psutil
import torch

GB = 1024 ** 3
RESOURCE_SAMPLE_INTERVAL = 1.0


def _cpu_model():
    """优先从 Windows 注册表读取可读的 CPU 型号，其次 /proc/cpuinfo。"""
    try:
        import winreg
        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        pass
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _nvidia_smi_path():
    p = shutil.which("nvidia-smi")
    if p:
        return p
    for cand in (r"C:\Windows\System32\nvidia-smi.exe",
                 r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
        if os.path.isfile(cand):
            return cand
    return None


def _number(value):
    try:
        return float(value)
    except ValueError:
        return None


def _query_nvidia_smi():
    exe = _nvidia_smi_path()
    if not exe:
        return []
    try:
        out = subprocess.check_output(
            [exe, "--query-gpu=index,uuid,pci.bus_id,name,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=5, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        rows = []
        for parts in csv.reader(io.StringIO(out), skipinitialspace=True):
            if len(parts) != 6:
                continue
            index, uuid, pci, name, total, util = [p.strip() for p in parts]
            rows.append(dict(index=int(index), uuid=uuid, pci_bus_id=pci,
                             name=name, total_mb=_number(total),
                             util_percent=_number(util)))
        return rows
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def _pci_key(value):
    try:
        domain, bus, slot = value.lower().split(':')
        device, function = slot.split('.')
        return tuple(int(v, 16) for v in (domain, bus, device, function))
    except (AttributeError, ValueError):
        return None


def _cuda_pci_bus_id(index):
    """CUDA driver 与 PyTorch 使用相同的可见设备顺序；不猜测物理编号。"""
    try:
        driver = (ctypes.WinDLL('nvcuda.dll') if os.name == 'nt'
                  else ctypes.CDLL('libcuda.so.1'))
        device = ctypes.c_int()
        buf = ctypes.create_string_buffer(64)
        if driver.cuInit(0) != 0:
            return None
        if driver.cuDeviceGet(ctypes.byref(device), int(index)) != 0:
            return None
        if driver.cuDeviceGetPCIBusId(buf, len(buf), device) != 0:
            return None
        return buf.value.decode('ascii')
    except (OSError, AttributeError):
        return None


def _resolve_gpu(index, rows):
    """优先 UUID，兼容旧版 torch 时查询 CUDA driver PCI 地址。"""
    if index is None:
        return None
    props = torch.cuda.get_device_properties(index)
    uuid = getattr(props, 'uuid', None)
    if uuid:
        matches = [r for r in rows if r['uuid'].lower() == str(uuid).lower()]
        if len(matches) == 1:
            return matches[0]
    pci = _pci_key(_cuda_pci_bus_id(index))
    matches = [r for r in rows if pci is not None and _pci_key(r['pci_bus_id']) == pci]
    return matches[0] if len(matches) == 1 else None


def collect_system_info(num_workers=None, batch_size=None):
    info = {
        'cpu_model': _cpu_model(),
        'cpu_physical_cores': psutil.cpu_count(logical=False),
        'cpu_logical_processors': psutil.cpu_count(logical=True),
        'memory_total_gb': round(psutil.virtual_memory().total / GB, 3),
        'num_workers': num_workers,
        'batch_size': batch_size,
        'gpus': [],
    }
    rows = _query_nvidia_smi()
    if rows:
        info['gpus'] = [dict(index=r['index'], uuid=r['uuid'], name=r['name'],
                            total_memory_gb=(round(r['total_mb'] / 1024, 3)
                                             if r['total_mb'] is not None else None))
                        for r in rows]
    elif torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info['gpus'].append(dict(cuda_index=i, name=p.name,
                                     total_memory_gb=round(p.total_memory / GB, 3)))
    return info


def format_system_info(info):
    lines = [f"CPU: {info['cpu_model']} ({info['cpu_physical_cores']} 物理核 / "
             f"{info['cpu_logical_processors']} 逻辑处理器)",
             f"内存容量: {info['memory_total_gb']} GiB",
             f"num_workers={info['num_workers']}, batch_size={info['batch_size']}"]
    for g in info['gpus']:
        label = f"GPU{g['index']}" if 'index' in g else f"cuda:{g['cuda_index']}"
        lines.append(f"{label}: {g['name']}, 显存容量 {g['total_memory_gb']} GiB")
    return '\n'.join(lines)


class ResourceMonitor:
    def __init__(self, num_workers=0, interval=RESOURCE_SAMPLE_INTERVAL, device='cuda'):
        self.num_workers = int(num_workers)
        self.interval = float(interval)
        if not math.isfinite(self.interval) or self.interval <= 0:
            raise ValueError('采样间隔必须是有限正数')
        self.device = torch.device(device)
        self.cuda = self.device.type == 'cuda' and torch.cuda.is_available()
        self.cuda_index = ((self.device.index if self.device.index is not None
                            else torch.cuda.current_device()) if self.cuda else None)
        gpu = _resolve_gpu(self.cuda_index, _query_nvidia_smi()) if self.cuda else None
        self.gpu_index = gpu['index'] if gpu else None
        self.gpu_uuid = gpu['uuid'] if gpu else None
        if self.cuda and gpu is None:
            warnings.warn('无法确认训练 GPU 与 nvidia-smi 的对应关系，GPU 利用率记录为 null')
        self._main_proc = psutil.Process()
        self._logical = psutil.cpu_count(logical=True) or 1
        self._previous_cpu = {}
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.RLock()
        self.samples = []
        self.started_at = self.ended_at = None
        self._started = self._ended = None
        self._last_mono = self._last_wall = None
        self._peak_allocated = None
        self.epoch = None
        self._epochs = {}
        self._epoch_started = self._epoch_started_at = None

    def _process_stats(self, now, wall):
        rss, uss, cpu_delta = 0, 0, 0.0
        rss_ok = uss_ok = cpu_ok = True
        current = {}
        try:
            procs = [self._main_proc, *self._main_proc.children(recursive=True)]
        except psutil.Error:
            return None, None, None
        for proc in procs:
            try:
                created = proc.create_time()
                key = (proc.pid, created)  # PID 重用不能沿用旧进程的 CPU 时间
                times = proc.cpu_times()
                total = times.user + times.system
                current[key] = total
                previous = self._previous_cpu.get(key)
                if previous is not None:
                    cpu_delta += max(0.0, total - previous)
                elif self._last_wall is not None and created >= self._last_wall:
                    cpu_delta += total  # 本采样区间内新启动的 DataLoader worker
                elif self._last_wall is not None:
                    cpu_ok = False
            except psutil.Error:
                cpu_ok = False
            try:
                rss += proc.memory_info().rss
            except psutil.Error:
                rss_ok = False
            try:
                # 旧版 psutil 用 memory_full_info；新版支持独立 USS 接口。
                memory = (proc.memory_footprint() if hasattr(proc, 'memory_footprint')
                          else proc.memory_full_info())
                uss += memory.uss
            except (psutil.Error, AttributeError, NotImplementedError):
                uss_ok = False
        elapsed = now - self._last_mono if self._last_mono is not None else 0
        cpu = cpu_delta / elapsed * 100 / self._logical if elapsed > 0 and cpu_ok else None
        self._previous_cpu = current
        self._last_mono, self._last_wall = now, wall
        return rss if rss_ok else None, uss if uss_ok else None, cpu

    def _take_sample(self):
        # 采样和轮次切换互斥，防止跨轮样本及 CPU 时间区间串入下一轮。
        with self._lock:
            self._take_sample_locked()

    def _take_sample_locked(self):
        now, wall = time.monotonic(), time.time()
        rss, uss, cpu = self._process_stats(now, wall)
        gpu_util = None
        if self.gpu_uuid is not None:
            gpu = next((r for r in _query_nvidia_smi() if r['uuid'] == self.gpu_uuid), None)
            if gpu is not None:
                gpu_util = gpu['util_percent']
        sample = dict(t=wall, epoch=self.epoch, rss_bytes=rss, uss_bytes=uss,
                      cpu_process_of_total_percent=cpu, gpu_util_percent=gpu_util)
        with self._lock:
            self.samples.append(sample)

    def _run(self):
        deadline = time.monotonic() + self.interval
        while not self._stop.wait(max(0, deadline - time.monotonic())):
            self._take_sample()
            deadline += self.interval
            if deadline <= time.monotonic():
                deadline = time.monotonic() + self.interval

    def start(self):
        if self.started_at is not None:
            raise RuntimeError('每个 ResourceMonitor 只能启动一次')
        if self.cuda:
            torch.cuda.synchronize(self.cuda_index)
            torch.cuda.reset_peak_memory_stats(self.cuda_index)
        self.started_at = datetime.now().astimezone().isoformat(timespec='milliseconds')
        self._started = time.monotonic()
        # 首次样本仅记录内存/GPU，CPU 建立时间基准，不把预热 0 纳入平均。
        self._take_sample()
        self._thread = threading.Thread(target=self._run, name='resource-monitor', daemon=True)
        self._thread.start()
        return dict(cuda_index=self.cuda_index, gpu_index=self.gpu_index, gpu_uuid=self.gpu_uuid)

    def _capture_peak(self):
        if self.cuda:
            peak = torch.cuda.max_memory_allocated(self.cuda_index)
            self._peak_allocated = max(self._peak_allocated or 0, peak)
            return peak
        return None

    def set_epoch(self, epoch):
        """开始本轮；保存此前峰值后重置 CUDA 峰值计数，不减基线。"""
        with self._lock:
            if self.started_at is None or self.ended_at is not None:
                raise RuntimeError('轮次必须在 start()/stop() 之间')
            epoch = int(epoch)
            if self.epoch is not None or epoch in self._epochs:
                raise RuntimeError('请先结束当前轮次，且不要重复记录轮次')
            if self.cuda:
                torch.cuda.synchronize(self.cuda_index)
                self._capture_peak()
                torch.cuda.reset_peak_memory_stats(self.cuda_index)
            self.epoch = epoch
            self._epoch_started = time.monotonic()
            self._epoch_started_at = datetime.now().astimezone().isoformat(timespec='milliseconds')
            # 本轮 CPU 从新时间基准开始，首条样本仅用于内存/GPU统计。
            self._previous_cpu = {}
            self._last_mono = self._last_wall = None
            self._take_sample()

    def end_epoch(self, epoch):
        """补采本轮末次样本并冻结汇总；即使本轮短于采样间隔也有记录。"""
        with self._lock:
            epoch = int(epoch)
            if epoch in self._epochs:
                return dict(self._epochs[epoch])
            if self.epoch != epoch:
                raise ValueError('结束的轮次与当前轮次不一致')
            if self.cuda:
                torch.cuda.synchronize(self.cuda_index)
            self._take_sample()
            allocated = self._capture_peak()
            ended = time.monotonic()
            ended_at = datetime.now().astimezone().isoformat(timespec='milliseconds')
            samples = [sample for sample in self.samples if sample.get('epoch') == epoch]
            result = self._summarize(samples, allocated, self._epoch_started_at,
                                     ended_at, self._epoch_started, ended)
            self._epochs[epoch] = result
            self.epoch = None
            return dict(result)

    def epoch_summary(self, epoch):
        """读取已结束轮次的固定结果，不会被后续轮次改变。"""
        with self._lock:
            return dict(self._epochs[int(epoch)])

    def per_epoch(self):
        with self._lock:
            return [dict(epoch=e, **self._epochs[e]) for e in sorted(self._epochs)]

    def stop(self):
        if self.started_at is None:
            raise RuntimeError('请先调用 start()')
        if self.ended_at is None:
            if self.cuda:
                torch.cuda.synchronize(self.cuda_index)
            self._stop.set()
            if self._thread is not None:
                self._thread.join()  # 等正在运行的采样结束，避免与末次采样并发
            if self.epoch is not None:
                self.end_epoch(self.epoch)
            else:
                self._take_sample()
            self._capture_peak()
            self._ended = time.monotonic()
            self.ended_at = datetime.now().astimezone().isoformat(timespec='milliseconds')
        return self.summary()

    def summary(self):
        with self._lock:
            samples = list(self.samples)
            if self.started_at is not None and self.ended_at is None:
                self._capture_peak()
            return self._summarize(samples, self._peak_allocated, self.started_at,
                                   self.ended_at, self._started, self._ended)

    def _summarize(self, samples, allocated, started_at, ended_at, started, ended):
        def values(key):
            return [s[key] for s in samples if s[key] is not None]
        def peak(key):
            vs = values(key)
            return round(max(vs) / GB, 6) if vs else None
        def average(key):
            vs = values(key)
            return round(sum(vs) / len(vs), 2) if vs else None
        return {
            'gpu_peak_allocated_gb': round(allocated / GB, 6) if allocated is not None else None,
            'rss_peak_gb': peak('rss_bytes'),
            'uss_peak_gb': peak('uss_bytes'),
            'cpu_process_avg_of_total_percent': average('cpu_process_of_total_percent'),
            'gpu_util_avg_percent': average('gpu_util_percent'),
            'samples': len(samples),
            'valid_samples': {k: len(values(k)) for k in (
                'rss_bytes', 'uss_bytes', 'cpu_process_of_total_percent', 'gpu_util_percent')},
            'sampling_started_at': started_at,
            'sampling_ended_at': ended_at,
            'duration_s': (round((ended if ended is not None else time.monotonic())
                                 - started, 3) if started is not None else 0),
            'sample_interval_s': self.interval,
            'cuda_index': self.cuda_index,
            'gpu_index': self.gpu_index,
            'gpu_uuid': self.gpu_uuid,
        }


def save_report(path, system_info, monitor, summary=None, *, run_type='training', run_info=None):
    """训练默认保留逐轮汇总；测试只保存整次测试汇总。"""
    if run_type not in ('training', 'test'):
        raise ValueError('run_type 必须为 training 或 test')
    payload = {
        'system': system_info,
        'summary': summary if summary is not None else monitor.summary(),
        'per_epoch': monitor.per_epoch(),
        'notes': {
            'memory': 'GB 字段单位为 GiB；显存为 torch.cuda.max_memory_allocated；'
                      'RSS/USS 为各次主进程与递归子进程之和的采样峰值，均不减基线。'
                      '每轮开始重置 CUDA 峰值统计，总体保留所有区间的最大值。',
            'cpu': '各采样区间进程树 CPU 时间增量 / 实际间隔 / 整机逻辑核数 × 100，'
                   '再对有效采样值求算术平均；首条预热不计入 CPU 平均。',
            'gpu': '按 UUID/PCI 地址确认训练用卡后，对该 GPU 的 nvidia-smi 利用率求采样平均；'
                   '包含同卡其他进程，无法确认设备或获取指标时为 null。',
            'sampling': '总体记录 start 到 stop 的整个区间（含验证及保存）；每轮记录 set_epoch 到 end_epoch，'
                        '起止各补一次采样；总体利用率按全部有效样本求平均，不对各轮均值简单平均。'
                        '设置间隔不等于实际间隔；进程退出或权限不足造成的缺失值不当作 0。'
                        '采样无法捕获两次采样间已启动又退出的进程。',
        },
    }
    if run_type == 'test':
        payload.pop('per_epoch')
        payload['run'] = dict(run_info or {})
        payload['run']['type'] = 'test'
        payload['notes']['memory'] = (
            'GB 字段单位为 GiB；显存为 torch.cuda.max_memory_allocated，'
            '测试监控开始时重置峰值；RSS/USS 为主进程及递归子进程之和的采样峰值，均不减基线。')
        payload['notes']['gpu'] = (
            '按 UUID/PCI 地址确认测试用卡后，仅对该 GPU 的 nvidia-smi 利用率求采样平均；'
            '包含同卡其他进程，无法确认设备或获取指标时为 null。')
        payload['notes']['sampling'] = (
            '仅记录 start 到 stop 的整次测试汇总，不分区域或 batch；起止各补一次采样。'
            '平均利用率按全部有效样本计算，设置间隔不等于实际间隔；'
            '缺失值不当作 0，无法捕获两次采样间已启动又退出的进程。')
        payload['notes']['num_workers'] = '测试直接串行读图，无 DataLoader worker，因此为 0。'
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return payload


def format_summary(summary):
    def fmt(key, unit):
        value = summary.get(key)
        return 'n/a' if value is None else f'{value:.3f} {unit}'
    return (
        f"显存 allocated 峰值: {fmt('gpu_peak_allocated_gb', 'GiB')}\n"
        f"进程树内存峰值: RSS {fmt('rss_peak_gb', 'GiB')}, USS {fmt('uss_peak_gb', 'GiB')}\n"
        f"CPU 平均（整机总容量）: {fmt('cpu_process_avg_of_total_percent', '%')}\n"
        f"GPU 平均利用率: {fmt('gpu_util_avg_percent', '%')}\n"
        f"采样数量: {summary['samples']}, 时长: {summary['duration_s']} s, "
        f"设置间隔: {summary['sample_interval_s']} s"
    )
