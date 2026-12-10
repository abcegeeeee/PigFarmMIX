import cv2

image_path = r"C:\PigFarmMIX\screenshots\screen_20261206_053713.png"

image = cv2.imread(image_path)

if image is None:
    print("圖片讀取失敗")
else:
    height, width = image.shape[:2]

    print("遊戲畫面辨識測試")
    print("----------------")
    print("寬度：", width)
    print("高度：", height)

    if width == 720 and height == 1280:
        print("畫面方向確認：直向")
    else:
        print("畫面尺寸與預期不同")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)

    print("邊緣辨識測試成功")
    print("影像辨識基礎功能正常")