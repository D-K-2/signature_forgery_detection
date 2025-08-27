try:
    from PIL import Image
except ImportError:
    import Image

import pytesseract
import cv2
import os
import numpy as np
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
def ocr_algo(filename):
    print("processing image through OCR algo...")
    images_dir = "static/uploads"
    input_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), images_dir)

    img = cv2.imread(os.path.join(input_path, filename))
    h, w, _ = img.shape
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([103, 79, 60])
    upper = np.array([129, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 10:
            cv2.drawContours(mask, [c], -1, (0, 0, 0), -1)

    mask = 255 - mask
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    data = pytesseract.image_to_data(Image.open(os.path.join(input_path, filename)))

    pleaseCd = [0, 0, 0, 0]
    aboveCd = [0, 0, 0, 0]

    for d in data.splitlines():
        d = d.split("\t")
        if len(d) == 12:
            if d[11].lower() == "please":
                pleaseCd[0] = int(d[6])
                pleaseCd[1] = int(d[7])
                pleaseCd[2] = int(d[8])
                pleaseCd[3] = int(d[9])
            if d[11].lower() == "above":
                aboveCd[0] = int(d[6])
                aboveCd[1] = int(d[7])
                aboveCd[2] = int(d[8])
                aboveCd[3] = int(d[9])

    lengthSign = aboveCd[0] + aboveCd[3] - pleaseCd[0]
    scaleY = 2
    scaleXL = 2.5
    scaleXR = 0.5
    lengthSignCd = [0, 0, 0, 0]
    lengthSignCd[0] = int(pleaseCd[0] - lengthSign * 2.5)
    lengthSignCd[1] = int(pleaseCd[1] - lengthSign * 2)

    cropImg = img[
        lengthSignCd[1]: lengthSignCd[1] + int(scaleY * lengthSign),
        lengthSignCd[0]: lengthSignCd[0] + int((scaleXL + scaleXR + 1) * lengthSign),
    ]

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "OCR_Results")
    if not os.path.exists(path):
        os.makedirs(path)

    s1 = "OCR_Result_" + filename
    if cropImg.size != 0:
        cv2.imwrite(os.path.join(path, s1), cropImg)
    
    print("Processing Complete.")
    return s1 # Return the filename of the processed image