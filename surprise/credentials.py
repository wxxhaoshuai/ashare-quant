"""Project-scoped macOS login Keychain. Never print credentials, pass them as argv or store in files."""

import ctypes as ct
import os
import re
import subprocess
import sys
from contextlib import ExitStack

from reconcile import checked

SERVICE = "ashare_quant.openai.api"
ACCOUNT = "OPENAI_API_KEY"

DIALOG = """
set resultBox to display dialog "请在这里粘贴本人的 OpenAI 项目 API 密钥。输入会隐藏，仅存入这台 Mac 的登录钥匙串，供 A 股研究项目使用。不会更改终端配置，也不会写进项目文件。\\n\\n没有密钥时请点取消。在浏览器的 OpenAI 开发者平台 API keys 页面可以创建。已有同名项目条目将被替换。" default answer "" with hidden answer buttons {"取消", "保存到钥匙串"} default button "保存到钥匙串" cancel button "取消" with title "A 股研究 · 配置 OpenAI API" giving up after 900
if gave up of resultBox then return ""
return text returned of resultBox
"""


def _keychain(action, value=None):
    """Use Security.framework with an exact service and account, default local keychain only."""
    if sys.platform != "darwin":
        return None
    checked(action in {"exists", "fetch", "save"}, "无效的钥匙串操作")
    cf = ct.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    sec = ct.CDLL("/System/Library/Frameworks/Security.framework/Security")
    ptr = ct.c_void_p

    def api(lib, name, result, *args):
        fn = getattr(lib, name)
        fn.argtypes = list(args)
        fn.restype = result
        return fn

    def const(name):
        return ptr.in_dll(cf if name.startswith("kCF") else sec, name)

    release = api(cf, "CFRelease", None, ptr)
    make_dict = api(cf, "CFDictionaryCreateMutable", ptr, ptr, ct.c_long, ptr, ptr)
    set_value = api(cf, "CFDictionarySetValue", None, ptr, ptr, ptr)
    make_text = api(cf, "CFStringCreateWithCString", ptr, ptr, ct.c_char_p, ct.c_uint32)
    make_bytes = api(cf, "CFDataCreate", ptr, ptr, ct.c_char_p, ct.c_long)
    read = api(sec, "SecItemCopyMatching", ct.c_int32, ptr, ct.POINTER(ptr))
    with ExitStack() as stack:

        def owned(handle):
            checked(handle, "钥匙串初始化失败")
            stack.callback(release, handle)
            return handle

        def mapping():
            return owned(make_dict(None, 0, None, None))

        def string(data):
            return owned(make_text(None, data.encode(), 0x08000100))

        query = mapping()
        set_value(query, const("kSecClass"), const("kSecClassGenericPassword"))
        set_value(query, const("kSecAttrService"), string(SERVICE))
        set_value(query, const("kSecAttrAccount"), string(ACCOUNT))
        if action == "save":
            data = value.encode("ascii")
            key = owned(make_bytes(None, data, len(data)))
            updates = mapping()
            set_value(updates, const("kSecValueData"), key)
            status = api(sec, "SecItemUpdate", ct.c_int32, ptr, ptr)(query, updates)
            if status == -25300:
                set_value(query, const("kSecValueData"), key)
                status = api(sec, "SecItemAdd", ct.c_int32, ptr, ptr)(query, None)
            checked(status == 0, f"macOS 钥匙串保存失败（状态 {status}）")
            return True
        result = ptr()
        if action == "fetch":
            set_value(query, const("kSecReturnData"), const("kCFBooleanTrue"))
        status = read(query, ct.byref(result) if action == "fetch" else None)
        if status == -25300:
            return None
        checked(status == 0, f"macOS 钥匙串读取失败（状态 {status}）")
        if action == "exists":
            return True
        owned(result)
        size = api(cf, "CFDataGetLength", ct.c_long, ptr)(result)
        checked(16 <= size <= 512, "项目钥匙串内容格式不正确")
        raw = api(cf, "CFDataGetBytePtr", ptr, ptr)(result)
        checked(raw, "钥匙串未返回内容")
        return ct.string_at(raw, size).decode("ascii", "replace")


def api_key():
    # Called only by an explicit cloud request. Verify, build and status have no secret access.
    return os.environ.get(ACCOUNT) or _keychain("fetch") or ""


def configure(check=False, from_env=False):
    if check:
        print("本进程环境变量", "已设置" if os.environ.get(ACCOUNT) else "不可用")
        print("项目专用钥匙串", "已设置" if _keychain("exists") else "未设置")
        return
    checked(
        sys.platform == "darwin",
        "仅 macOS 支持本机钥匙串，其他系统直接使用 OPENAI_API_KEY",
    )
    if from_env:
        value = os.environ.get(ACCOUNT, "")
    else:
        box = subprocess.run(
            ["/usr/bin/osascript", "-e", DIALOG],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=930,
            check=False,
        )
        checked(
            box.returncode == 0 and box.stdout.strip(), "未收到本机输入，未修改钥匙串"
        )
        value = box.stdout.decode("utf8", "replace").strip()
    checked(
        re.fullmatch(r"sk-[a-zA-Z0-9_-]{16,509}", value),
        "未识别为项目 API 密钥，未保存。请仅粘贴密钥本身。",
    )
    _keychain("save", value)
    checked(_keychain("fetch") == value, "钥匙串保存后核对失败")
    print("OpenAI 项目密钥已保存到本机钥匙串并核对。未打印密钥，尚未请求模型。")
