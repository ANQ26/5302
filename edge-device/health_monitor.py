import time
import logging
import threading
import os
import sys
from typing import Dict, Optional, Any, Callable, List
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum


try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


class HealthStatus(Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


@dataclass
class SystemMetrics:
    timestamp: float
    cpu_percent: float
    memory_percent: float
    disk_percent: float
    memory_available_bytes: int
    disk_available_bytes: int
    network_bytes_sent: int
    network_bytes_recv: int
    cpu_temperature: Optional[float] = None
    load_avg: Optional[List[float]] = None
    process_count: Optional[int] = None
    uptime_seconds: Optional[float] = None


@dataclass
class HealthCheckResult:
    status: HealthStatus
    metrics: SystemMetrics
    warnings: List[str]
    criticals: List[str]
    timestamp: float


class HealthMonitor:
    def __init__(self,
                 check_interval_seconds: int = 30,
                 cpu_threshold_percent: float = 90.0,
                 memory_threshold_percent: float = 90.0,
                 disk_threshold_percent: float = 90.0,
                 restart_on_failure: bool = True,
                 max_restart_count: int = 5,
                 restart_window_minutes: int = 60,
                 logger: Optional[logging.Logger] = None):
        
        self.logger = logger or logging.getLogger(__name__)
        
        self.check_interval_seconds = check_interval_seconds
        self.cpu_threshold_percent = cpu_threshold_percent
        self.memory_threshold_percent = memory_threshold_percent
        self.disk_threshold_percent = disk_threshold_percent
        self.restart_on_failure = restart_on_failure
        self.max_restart_count = max_restart_count
        self.restart_window_minutes = restart_window_minutes
        
        self._is_running = False
        self._monitor_thread = None
        self._lock = threading.Lock()
        
        self._last_metrics: Optional[SystemMetrics] = None
        self._last_health_check: Optional[HealthCheckResult] = None
        self._restart_timestamps: List[float] = []
        self._network_io_counters = None
        self._start_time = time.time()
        
        self._callbacks: Dict[str, List[Callable]] = {
            'warning': [],
            'critical': [],
            'healthy': [],
            'metrics': []
        }
        
        if not PSUTIL_AVAILABLE:
            self.logger.warning(
                "psutil not installed. Some health monitoring features will be disabled. "
                "Install with: pip install psutil"
            )
        
        self.logger.info(
            f"HealthMonitor initialized: "
            f"check_interval={check_interval_seconds}s, "
            f"cpu_threshold={cpu_threshold_percent}%, "
            f"memory_threshold={memory_threshold_percent}%, "
            f"disk_threshold={disk_threshold_percent}%"
        )
    
    def start(self):
        if self._is_running:
            self.logger.warning("HealthMonitor is already running")
            return
        
        self._is_running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        self.logger.info("HealthMonitor started")
    
    def stop(self):
        self._is_running = False
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5)
        self.logger.info("HealthMonitor stopped")
    
    def _monitor_loop(self):
        while self._is_running:
            try:
                metrics = self._collect_metrics()
                self._last_metrics = metrics
                
                for callback in self._callbacks['metrics']:
                    try:
                        callback(metrics)
                    except Exception as e:
                        self.logger.error(f"Error in metrics callback: {e}")
                
                health_result = self._check_health(metrics)
                self._last_health_check = health_result
                
                if health_result.status == HealthStatus.WARNING:
                    for callback in self._callbacks['warning']:
                        try:
                            callback(health_result)
                        except Exception as e:
                            self.logger.error(f"Error in warning callback: {e}")
                
                elif health_result.status == HealthStatus.CRITICAL:
                    for callback in self._callbacks['critical']:
                        try:
                            callback(health_result)
                        except Exception as e:
                            self.logger.error(f"Error in critical callback: {e}")
                    
                    if self.restart_on_failure:
                        self._check_and_restart(health_result)
                
                elif health_result.status == HealthStatus.HEALTHY:
                    for callback in self._callbacks['healthy']:
                        try:
                            callback(health_result)
                        except Exception as e:
                            self.logger.error(f"Error in healthy callback: {e}")
                
            except Exception as e:
                self.logger.error(f"Error in monitor loop: {e}")
            
            time.sleep(self.check_interval_seconds)
    
    def _collect_metrics(self) -> SystemMetrics:
        timestamp = time.time()
        
        if not PSUTIL_AVAILABLE:
            return SystemMetrics(
                timestamp=timestamp,
                cpu_percent=0.0,
                memory_percent=0.0,
                disk_percent=0.0,
                memory_available_bytes=0,
                disk_available_bytes=0,
                network_bytes_sent=0,
                network_bytes_recv=0,
                uptime_seconds=timestamp - self._start_time
            )
        
        try:
            cpu_percent = psutil.cpu_percent(interval=1)
        except:
            cpu_percent = 0.0
        
        try:
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_available_bytes = memory.available
        except:
            memory_percent = 0.0
            memory_available_bytes = 0
        
        try:
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent
            disk_available_bytes = disk.free
        except:
            try:
                disk = psutil.disk_usage(os.getcwd())
                disk_percent = disk.percent
                disk_available_bytes = disk.free
            except:
                disk_percent = 0.0
                disk_available_bytes = 0
        
        try:
            current_io = psutil.net_io_counters()
            if self._network_io_counters is None:
                network_bytes_sent = 0
                network_bytes_recv = 0
            else:
                network_bytes_sent = current_io.bytes_sent - self._network_io_counters.bytes_sent
                network_bytes_recv = current_io.bytes_recv - self._network_io_counters.bytes_recv
            self._network_io_counters = current_io
        except:
            network_bytes_sent = 0
            network_bytes_recv = 0
        
        cpu_temperature = self._get_cpu_temperature()
        
        try:
            load_avg = list(psutil.getloadavg()) if hasattr(psutil, 'getloadavg') else None
        except:
            load_avg = None
        
        try:
            process_count = len(psutil.pids())
        except:
            process_count = None
        
        try:
            uptime_seconds = time.time() - psutil.boot_time()
        except:
            uptime_seconds = time.time() - self._start_time
        
        return SystemMetrics(
            timestamp=timestamp,
            cpu_percent=cpu_percent,
            memory_percent=memory_percent,
            disk_percent=disk_percent,
            memory_available_bytes=memory_available_bytes,
            disk_available_bytes=disk_available_bytes,
            network_bytes_sent=network_bytes_sent,
            network_bytes_recv=network_bytes_recv,
            cpu_temperature=cpu_temperature,
            load_avg=load_avg,
            process_count=process_count,
            uptime_seconds=uptime_seconds
        )
    
    def _get_cpu_temperature(self) -> Optional[float]:
        if not PSUTIL_AVAILABLE:
            return None
        
        try:
            temps = psutil.sensors_temperatures()
            for name, entries in temps.items():
                for entry in entries:
                    if entry.current > 0:
                        return float(entry.current)
        except:
            pass
        
        return None
    
    def _check_health(self, metrics: SystemMetrics) -> HealthCheckResult:
        warnings = []
        criticals = []
        status = HealthStatus.HEALTHY
        
        warning_threshold = 0.8
        critical_threshold = 0.95
        
        if metrics.cpu_percent > self.cpu_threshold_percent * warning_threshold:
            if metrics.cpu_percent > self.cpu_threshold_percent:
                criticals.append(f"CPU usage critical: {metrics.cpu_percent:.1f}%")
                status = HealthStatus.CRITICAL
            else:
                warnings.append(f"CPU usage high: {metrics.cpu_percent:.1f}%")
                if status == HealthStatus.HEALTHY:
                    status = HealthStatus.WARNING
        
        if metrics.memory_percent > self.memory_threshold_percent * warning_threshold:
            if metrics.memory_percent > self.memory_threshold_percent:
                criticals.append(f"Memory usage critical: {metrics.memory_percent:.1f}%")
                status = HealthStatus.CRITICAL
            else:
                warnings.append(f"Memory usage high: {metrics.memory_percent:.1f}%")
                if status == HealthStatus.HEALTHY:
                    status = HealthStatus.WARNING
        
        if metrics.disk_percent > self.disk_threshold_percent * warning_threshold:
            if metrics.disk_percent > self.disk_threshold_percent:
                criticals.append(f"Disk usage critical: {metrics.disk_percent:.1f}%")
                status = HealthStatus.CRITICAL
            else:
                warnings.append(f"Disk usage high: {metrics.disk_percent:.1f}%")
                if status == HealthStatus.HEALTHY:
                    status = HealthStatus.WARNING
        
        return HealthCheckResult(
            status=status,
            metrics=metrics,
            warnings=warnings,
            criticals=criticals,
            timestamp=metrics.timestamp
        )
    
    def _check_and_restart(self, health_result: HealthCheckResult):
        now = time.time()
        window_start = now - (self.restart_window_minutes * 60)
        
        self._restart_timestamps = [
            ts for ts in self._restart_timestamps if ts > window_start
        ]
        
        if len(self._restart_timestamps) >= self.max_restart_count:
            self.logger.warning(
                f"Max restart count ({self.max_restart_count}) reached in window. "
                f"Not restarting. Criticals: {health_result.criticals}"
            )
            return
        
        self._restart_timestamps.append(now)
        self.logger.warning(
            f"System health critical. Restarting application. "
            f"Criticals: {health_result.criticals}"
        )
        
        self._restart_application()
    
    def _restart_application(self):
        try:
            python = sys.executable
            os.execv(python, [python] + sys.argv)
        except Exception as e:
            self.logger.error(f"Failed to restart application: {e}")
    
    def register_callback(self, event_type: str, callback: Callable):
        if event_type in self._callbacks:
            self._callbacks[event_type].append(callback)
            self.logger.info(f"Registered callback for event: {event_type}")
        else:
            self.logger.warning(f"Unknown event type: {event_type}")
    
    def get_last_metrics(self) -> Optional[SystemMetrics]:
        return self._last_metrics
    
    def get_last_health_check(self) -> Optional[HealthCheckResult]:
        return self._last_health_check
    
    def get_status(self) -> Dict:
        last_check = self._last_health_check
        last_metrics = self._last_metrics
        
        return {
            'is_running': self._is_running,
            'status': last_check.status.value if last_check else HealthStatus.UNKNOWN.value,
            'last_check_timestamp': last_check.timestamp if last_check else None,
            'restart_count': len(self._restart_timestamps),
            'metrics': {
                'cpu_percent': last_metrics.cpu_percent if last_metrics else None,
                'memory_percent': last_metrics.memory_percent if last_metrics else None,
                'disk_percent': last_metrics.disk_percent if last_metrics else None,
                'uptime_seconds': last_metrics.uptime_seconds if last_metrics else None
            } if last_metrics else {},
            'thresholds': {
                'cpu_threshold_percent': self.cpu_threshold_percent,
                'memory_threshold_percent': self.memory_threshold_percent,
                'disk_threshold_percent': self.disk_threshold_percent
            }
        }
    
    def check_immediate(self) -> Optional[HealthCheckResult]:
        if not PSUTIL_AVAILABLE:
            return None
        
        metrics = self._collect_metrics()
        result = self._check_health(metrics)
        return result


def create_health_monitor(config_dict: Dict = None, logger: logging.Logger = None) -> HealthMonitor:
    config_dict = config_dict or {}
    health_config = config_dict.get('health_monitoring', {})
    
    return HealthMonitor(
        check_interval_seconds=health_config.get('check_interval_seconds', 30),
        cpu_threshold_percent=health_config.get('cpu_threshold_percent', 90.0),
        memory_threshold_percent=health_config.get('memory_threshold_percent', 90.0),
        disk_threshold_percent=health_config.get('disk_threshold_percent', 90.0),
        restart_on_failure=health_config.get('restart_on_failure', True),
        max_restart_count=health_config.get('max_restart_count', 5),
        restart_window_minutes=health_config.get('restart_window_minutes', 60),
        logger=logger
    )


if __name__ == "__main__":
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing HealthMonitor")
    print("=" * 50)
    
    monitor = HealthMonitor(
        check_interval_seconds=2,
        cpu_threshold_percent=80.0,
        memory_threshold_percent=80.0,
        disk_threshold_percent=90.0
    )
    
    def on_metrics(metrics):
        print(f"\n[Metrics] CPU: {metrics.cpu_percent:.1f}%, "
              f"Memory: {metrics.memory_percent:.1f}%, "
              f"Disk: {metrics.disk_percent:.1f}%")
    
    def on_warning(result):
        print(f"\n[WARNING] {result.warnings}")
    
    def on_critical(result):
        print(f"\n[CRITICAL] {result.criticals}")
    
    monitor.register_callback('metrics', on_metrics)
    monitor.register_callback('warning', on_warning)
    monitor.register_callback('critical', on_critical)
    
    print("\nStarting monitor...")
    monitor.start()
    
    print(f"\nStatus: {monitor.get_status()}")
    
    print("\nRunning for 10 seconds...")
    try:
        time.sleep(10)
    except KeyboardInterrupt:
        pass
    
    print(f"\nFinal status: {monitor.get_status()}")
    
    print("\nStopping monitor...")
    monitor.stop()
    
    print("Done.")
