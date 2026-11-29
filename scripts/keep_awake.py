#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""오래 걸리는 작업이 도는 동안만 PC 가 유휴 절전에 들어가지 않게 한다. Windows 설정은 바꾸지 않는다.

  python scripts/keep_awake.py <이 파일이 생기면 끝낸다> [최대 시간(시간 단위), 기본 10]

이 프로세스가 살아 있는 동안만 효과가 있다(창을 닫거나 작업이 끝나면 풀린다). 화면 꺼짐은 막지 않는다.
Windows 가 아니면 아무것도 하지 않고 기다리기만 한다.
"""
import os
import sys
import time

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
stop = sys.argv[1]
deadline = time.time() + float(sys.argv[2] if len(sys.argv) > 2 else 10) * 3600
kernel32 = None
if os.name == "nt":
    import ctypes
    kernel32 = ctypes.windll.kernel32
    prev = kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    print(f"[keep_awake] 절전 방지 {'켬' if prev else '실패'} (pid {os.getpid()})", flush=True)
while not os.path.exists(stop) and time.time() < deadline:
    time.sleep(10)
if kernel32 is not None:
    kernel32.SetThreadExecutionState(ES_CONTINUOUS)
