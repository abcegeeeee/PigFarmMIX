
import cv2
import numpy as np
from pathlib import Path

# 樣本資料夾
INPUT_DIR = Path("dataset/feed_samples")
OUTPUT_DIR = INPUT_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_feed(image):

    # 只分析飼料主要出現的地面區域
    y_start = 480
    y_end = 900
    ground = image[y_start:y_end, 0:720]

    # HSV 色彩轉換
    hsv = cv2.cvtColor(ground, cv2.COLOR_BGR2HSV)

    # 篩選明亮的淡黃色區域
    lower = np.array([18, 65, 190])
    upper = np.array([38, 145, 255])

    mask = cv2.inRange(hsv, lower, upper)

    # 合併同一堆飼料的顆粒
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (9, 9)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )

    mask = cv2.dilate(
        mask, kernel, iterations=1
    )

    # 尋找連通區域
    num_labels, labels, stats, centers = (
        cv2.connectedComponentsWithStats(mask, 8)
    )

    result = image.copy()
    candidates = []

    for i in range(1, num_labels):

        x, y, w, h, area = stats[i]

        # 篩選符合飼料堆大小的區域
        if (
            1000 < area < 6000
            and 55 < w < 130
            and 30 < h < 90
	    and y > 70
        ):
            candidates.append((x, y, w, h, area))

    # 由上到下、由左到右排序
    candidates.sort(key=lambda item: (item[1], item[0]))

    # 繪製辨識框
    for count, (x, y, w, h, area) in enumerate(
        candidates, start=1
    ):

        y += y_start

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            str(count),
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    return len(candidates), result, mask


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

        if image.shape[1] != 720 or image.shape[0] != 1280:
            print("圖片尺寸不符，暫不辨識：", file.name)
            continue

        count, result, mask = detect_feed(image)

        cv2.imwrite(
            str(OUTPUT_DIR / file.name),
            result
        )

        cv2.imwrite(
            str(OUTPUT_DIR / (file.stem + "_mask.png")),
            mask
        )

        print("----------------------------")
        print("圖片：", file.name)
        print("初步辨識飼料堆數：", count)
        print("結果已儲存")

    print("----------------------------")
    print("第二輪辨識完成！")
    print("請檢查 dataset/feed_samples/results")


if __name__ == "__main__":
    main()
