# Imports...
from PIL import Image

import os
import numpy as np
import cv2

def lineSweep_algo(filename):
    print("processing image through line sweep algo...")
    images_dir = "static/OCR_Results"
    input_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), images_dir)
    
    img = Image.open(os.path.join(input_path, filename))
    temp = np.array(img)
    grayscale = img.convert("L")
    xtra, thresh = cv2.threshold(
        np.array(grayscale), 128, 255, cv2.THRESH_BINARY_INV
    )
    rows = thresh.shape[0]
    cols = thresh.shape[1]
    flagx = 0
    indexStartX = 0
    indexEndX = 0
    for i in range(rows):
        line = thresh[i, :]
        if flagx == 0:
            ele = [255]
            mask = np.isin(ele, line)
            if True in mask:
                indexStartX = i
                flagx = 1
        elif flagx == 1:
            ele = [255]
            mask = np.isin(ele, line)
            if True in mask:
                indexEndX = i
            elif indexStartX + 5 > indexEndX:
                indexStartX = 0
                flagx = 0
            else:
                break

    flagy = 0
    indexStartY = 0
    indexEndY = 0
    for j in range(cols):
        line = thresh[indexStartX:indexEndX, j : j + 20]
        if flagy == 0:
            ele = [255]
            mask = np.isin(ele, line)
            if True in mask:
                indexStartY = j
                flagy = 1
        elif flagy == 1:
            ele = [255]
            mask = np.isin(ele, line)
            if True in mask:
                indexEndY = j
            elif indexStartY + 20 > indexEndY:
                indexStartY = 0
                flagy = 0
            else:
                break

    temp_np = temp[
        indexStartX : indexEndX + 1, indexStartY : indexEndY + 1
    ]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "LineSweep_Results")
    if not os.path.exists(path):
        os.makedirs(path)

    s1 = "LineSweep_Result_" + filename
    cv2.imwrite(os.path.join(path, s1), temp_np)
    
    print("Processing Complete.")
    return s1 # Return the filename of the processed image