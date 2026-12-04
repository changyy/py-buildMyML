"""已知的教學資料：工具不下載，只認得檔案（sha256）並告訴你來源與使用條件。"""

KNOWN = {
    "db6df9666818c69a753cd85d743e01502c8518b00579b6aada0d4fc5a66ccb9d": {
        "name": "titanic3",
        "what": "鐵達尼號 1,309 位乘客（Frank E. Harrell Jr.、Thomas Cason 整理，出自 Encyclopedia Titanica）",
        "source": "https://hbiostat.org/data/repo/titanic3.csv",
        "terms": "OpenML 收錄並標示 Public：https://api.openml.org/d/40945",
        "download": "curl -L -o titanic3.csv https://hbiostat.org/data/repo/titanic3.csv",
    },
}


def lookup(sha256):
    return KNOWN.get(sha256)
