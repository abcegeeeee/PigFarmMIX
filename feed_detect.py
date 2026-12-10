
import cv2
import numpy as np
from pathlib import Path

# 樣本資料夾
INPUT_DIR = Path("dataset/feed_samples")
OUTPUT_DIR = INPUT_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def detect_feed(image):
    # 只分析豬舍地面，排除上方介面與下方按鈕
    ground = image[430:930, 0:720]

    # 轉換成 HSV 色彩
    hsv = cv2.cvtColor(ground, cv2.COLOR_BGR2HSV)

    # 初步篩選黃色、淡黃色區域
    lower = np.array([15, 30, 150])
    upper = np.array([40, 200, 255])
    mask = cv2.inRange(hsv, lower, upper)

    # 合併相鄰的飼料顆粒
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )
    mask = cv2.dilate(mask, kernel, iterations=1)

    # 尋找輪廓
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    result = image.copy()
    count = 0

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        # 初步排除太小或太大的區域
        if 200 < area < 6000 and 25 < w < 115 and 12 < h < 90:
            count += 1

            # 加回地面裁切區的座標
            y += 430

            cv2.rectangle(
                result, (x, y), (x + w, y + h),
                (0, 255, 0), 2
            )

            cv2.putText(
                result, str(count), (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

    return count, result, mask


def main():
    files = sorted(INPUT_DIR.glob("*.png"))

    if not files:
        print("找不到 PNG 樣本圖片！")
        return

    for file in files:
        image = cv2.imread(str(file))

        if image is None:
            print("圖片讀取失敗：", file.name)
            continue

        count, result, mask = detect_feed(image)

        cv2.imwrite(
            str(OUTPUT_DIR / file.name), result
        )

        cv2.imwrite(
            str(OUTPUT_DIR / (file.stem + "_mask.png")), mask
        )

        print("----------------------------")
        print("圖片：", file.name)
        print("初步辨識飼料堆數：", count)
        print("結果已儲存")

    print("----------------------------")
    print("第一輪辨識完成！")
    print("請檢查 dataset/feed_samples/results")


if __name__ == "__main__":
    main()
