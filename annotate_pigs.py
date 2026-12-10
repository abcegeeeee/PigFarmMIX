
import cv2
from pathlib import Path

IMAGE_PATH = Path(
    r"C:\PigFarmMIX\dataset\images\train\pig_001.png"
)

LABEL_PATH = Path(
    r"C:\PigFarmMIX\dataset\labels\train\pig_001.txt"
)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("找不到 pig_001.png")

height, width = image.shape[:2]

# 縮小顯示，方便在電腦螢幕上操作
scale = min(1.0, 850 / height, 1100 / width)
display_image = cv2.resize(
    image,
    (int(width * scale), int(height * scale))
)

boxes = []
drawing = False
start_x = start_y = 0

def redraw():
    view = display_image.copy()

    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(
            view,
            (int(x1 * scale), int(y1 * scale)),
            (int(x2 * scale), int(y2 * scale)),
            (0, 255, 0), 2
        )

    cv2.imshow("Pig Annotation", view)

def mouse_event(event, x, y, flags, param):
    global drawing, start_x, start_y

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = x, y

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False

        x1 = min(start_x, x) / scale
        y1 = min(start_y, y) / scale
        x2 = max(start_x, x) / scale
        y2 = max(start_y, y) / scale

        if x2 - x1 >= 5 and y2 - y1 >= 5:
            boxes.append((x1, y1, x2, y2))

        redraw()

cv2.namedWindow("Pig Annotation")
cv2.setMouseCallback("Pig Annotation", mouse_event)

redraw()

print("操作說明：")
print("滑鼠左鍵拖曳：框選豬隻")
print("S：儲存標記")
print("U：取消上一個框")
print("Q：離開")

while True:
    key = cv2.waitKey(30) & 0xFF

    if key == ord("s"):
        with open(LABEL_PATH, "w", encoding="utf-8") as f:
            for x1, y1, x2, y2 in boxes:
                center_x = ((x1 + x2) / 2) / width
                center_y = ((y1 + y2) / 2) / height
                box_width = (x2 - x1) / width
                box_height = (y2 - y1) / height

                f.write(
                    f"0 {center_x:.6f} {center_y:.6f} "
                    f"{box_width:.6f} {box_height:.6f}\n"
                )

        print("標記儲存成功！")
        print("標記數量：", len(boxes))
        print("儲存位置：", LABEL_PATH)

    elif key == ord("u"):
        if boxes:
            boxes.pop()
            redraw()
            print("已取消上一個框")

    elif key == ord("q"):
        break

cv2.destroyAllWindows()
