"""检查 D:\\duck\\setup\\ 下所有 .ps1 是否能被 Windows PowerShell 5.1 正确解析 (只读诊断)。

背景: Windows PowerShell 5.1 对 **没有 BOM** 的 .ps1 按系统 ANSI 代码页 (本机 GBK) 解码。
UTF-8 中文会被解成乱码，某些字节组合会产生游离的引号/反引号，导致整个脚本解析失败。
本脚本只报告，不做任何修改。

用法:
    uv run python -I D:/duck/setup/check_ps1_encoding.py
"""
import pathlib
import subprocess

PS = (
    "$e=$null;$t=$null;"
    "[System.Management.Automation.Language.Parser]::ParseFile('{p}',[ref]$t,[ref]$e)>$null;"
    "if($e.Count -eq 0){{'OK'}}else{{$e[0].Extent.StartLineNumber.ToString()+': '+$e[0].Message}}"
)


def parse(path: pathlib.Path) -> str:
    cmd = "powershell -NoProfile -Command \"" + PS.format(p=str(path).replace("\\", "\\\\")) + "\""
    r = subprocess.run(cmd, capture_output=True, text=True)
    return (r.stdout.strip() or r.stderr.strip()[:100])


def main() -> int:
    root = pathlib.Path(r"D:\duck\setup")
    bad = 0
    for p in sorted(root.glob("*.ps1")):
        raw = p.read_bytes()
        has_bom = raw.startswith(b"\xef\xbb\xbf")
        status = parse(p)
        ok = status == "OK"
        bad += 0 if ok else 1
        print(f"[{'OK  ' if ok else 'FAIL'}] {p.name:26s} UTF8-BOM={has_bom!s:5s} {status}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
