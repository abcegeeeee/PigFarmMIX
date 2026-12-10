
import subprocess
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

# ADB 設定
ADB = r"C:\LDPlayer\LDPlayer9\adb.exe"
DEVICE = "emulator-5554"

# 截圖資料夾
OUTPUT_DIR = Path("screenshots")
OUTPUT_DIR.mkdir(exist_ok=True)


def capture_screen():
    print("正在連接 LDPlayer 9...")

    command = [
        ADB,
        "-s", DEVICE,
        "exec-out",
        "screencap", "-p"
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            check=True,
            timeout=30
        )

        image_data = np.frombuffer(
            result.stdout,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_data,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise RuntimeError("圖片解碼失敗")

        filename = datetime.now().strftime(
            "screen_%Y%m%d_%H%M%S.png"
        )

        output_path = OUTPUT_DIR / filename

        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError("圖片儲存失敗")

        print("截圖成功！")
        print("圖片尺寸：", image.shape)
        print("儲存位置：", output_path.resolve())

    except subprocess.TimeoutExpired:
        print("錯誤：ADB 擷取畫面逾時")

    except subprocess.CalledProcessError as e:
        print("錯誤：ADB 執行失敗")
        print(e.stderr.decode(errors="replace"))

    except Exception as e:
        print("發生錯誤：", e)


if __name__ == "__main__":
    capture_screen()
