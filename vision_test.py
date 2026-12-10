
import cv2
from pathlib import Path

image_path = Path(
    r"C:\PigFarmMIX\screenshots\screen_20261206_053713.png"
)

image = cv2.imread(str(image_path))

if image is None:
    print("圖片讀取失敗！")
else:
    height, width, channels = image.shape

    print("圖片讀取成功！")
    print("圖片寬度：", width)
    print("圖片高度：", height)
    print("色彩通道：", channels)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    print("灰階轉換成功！")
