import numpy as np
from os import listdir
from sklearn.svm import LinearSVC
import cv2
from PIL import Image
from sklearn import svm
import imagehash
from scipy.cluster.vq import kmeans, vq
from sklearn.preprocessing import StandardScaler
from sklearn import tree
from sklearn import linear_model
import preproc
import features
import pickle
import os # Import the os module

def svm_algo(filename):
       # This part of the code is for prediction only, not training
    image_test_paths = "static/LineSweep_Results"
    image_test = [filename] # Now it only processes the given filename

    if not os.path.exists(os.path.join(image_test_paths, filename)):
        print("Test image not found at specified path.")
        return "No test image"

    # Load the pre-trained model for prediction
    try:
        with open('model.pkl', 'rb') as file:
            clf = pickle.load(file)
    except FileNotFoundError:
        print("model.pkl not found. Training a new model...")
        clf = train_and_save_model()
    def preprocess_image(path, display=False):
        return preproc.preproc(path, display=display)

    des_list = []
    def sift(im, path, display=False):
        raw_image = cv2.imread(path)
        try:
            sift_detector = cv2.xfeatures2d.SIFT_create()
        except AttributeError:
            sift_detector = cv2.SIFT_create()
        kp, des = sift_detector.detectAndCompute(im, None)
        if display:
            cv2.drawKeypoints(im, kp, raw_image)
            cv2.imshow('sift_keypoints.jpg', cv2.resize(raw_image, (0, 0), fx=3, fy=3))
            cv2.waitKey()
        return (path, des)


    # Predict on the new test image
    test_image_features = []
    des_list_test = []

        # The loop is no longer needed since we are processing a single image
    image_path = os.path.join(image_test_paths, filename)
    preprocessed_image = preprocess_image(image_path)
    phash = imagehash.phash(Image.open(image_path))
    aspect_ratio, bounding_rect_area, convex_hull_area, contours_area = \
        features.get_contour_features(preprocessed_image.copy(), display=False)
    phash_int = int(str(phash), 16)
    test_image_features = [
        aspect_ratio, convex_hull_area / bounding_rect_area, contours_area / bounding_rect_area,
        features.Ratio(preprocessed_image.copy()), features.Centroid(preprocessed_image.copy())[0],
        features.Centroid(preprocessed_image.copy())[1], features.EccentricitySolidity(preprocessed_image.copy())[0],
        features.EccentricitySolidity(preprocessed_image.copy())[1], features.SkewKurtosis(preprocessed_image.copy())[0][0],
        features.SkewKurtosis(preprocessed_image.copy())[0][1], features.SkewKurtosis(preprocessed_image.copy())[1][0],
        features.SkewKurtosis(preprocessed_image.copy())[1][1]
    ]

    # The prediction part is now much simpler
    prediction = clf.predict([test_image_features])[0]
    print(f"Prediction result: {prediction}")
    result = "Genuine" if prediction == 2 else "Forged"

    print("Processing Complete. 12344667788999090")
    return result


def train_and_save_model():
    genuine_image_filenames = listdir("data/genuine")
    forged_image_filenames = listdir("data/forged")
    genuine_image_paths = "data/genuine"
    forged_image_paths = "data/forged"

    all_im_features = []
    all_labels = []

    def preprocess_image(path, display=False):
        return preproc.preproc(path, display=display)

    des_list = []
    def sift(im, path, display=False):
        raw_image = cv2.imread(path)
        try:
            sift_detector = cv2.xfeatures2d.SIFT_create()
        except AttributeError:
            sift_detector = cv2.SIFT_create()
        kp, des = sift_detector.detectAndCompute(im, None)
        return (path, des)
    

    # Process genuine images
    for name in genuine_image_filenames:
        image_path = os.path.join(genuine_image_paths, name)
        preprocessed_image = preprocess_image(image_path)
        im_features = [features.get_contour_features(preprocessed_image.copy())[0],
                       features.get_contour_features(preprocessed_image.copy())[2] / features.get_contour_features(preprocessed_image.copy())[1],
                       features.get_contour_features(preprocessed_image.copy())[3] / features.get_contour_features(preprocessed_image.copy())[1],
                       features.Ratio(preprocessed_image.copy()), features.Centroid(preprocessed_image.copy())[0],
                       features.Centroid(preprocessed_image.copy())[1], features.EccentricitySolidity(preprocessed_image.copy())[0],
                       features.EccentricitySolidity(preprocessed_image.copy())[1], features.SkewKurtosis(preprocessed_image.copy())[0][0],
                       features.SkewKurtosis(preprocessed_image.copy())[0][1], features.SkewKurtosis(preprocessed_image.copy())[1][0],
                       features.SkewKurtosis(preprocessed_image.copy())[1][1]]
        all_im_features.append(im_features)
        all_labels.append(2) # 2 for genuine

    # Process forged images
    for name in forged_image_filenames:
        image_path = os.path.join(forged_image_paths, name)
        preprocessed_image = preprocess_image(image_path)
        im_features = [features.get_contour_features(preprocessed_image.copy())[0],
                       features.get_contour_features(preprocessed_image.copy())[2] / features.get_contour_features(preprocessed_image.copy())[1],
                       features.get_contour_features(preprocessed_image.copy())[3] / features.get_contour_features(preprocessed_image.copy())[1],
                       features.Ratio(preprocessed_image.copy()), features.Centroid(preprocessed_image.copy())[0],
                       features.Centroid(preprocessed_image.copy())[1], features.EccentricitySolidity(preprocessed_image.copy())[0],
                       features.EccentricitySolidity(preprocessed_image.copy())[1], features.SkewKurtosis(preprocessed_image.copy())[0][0],
                       features.SkewKurtosis(preprocessed_image.copy())[0][1], features.SkewKurtosis(preprocessed_image.copy())[1][0],
                       features.SkewKurtosis(preprocessed_image.copy())[1][1]]
        all_im_features.append(im_features)
        all_labels.append(1) # 1 for forged

    # Convert lists to numpy arrays
    X_train = np.array(all_im_features)
    y_train = np.array(all_labels)

    # Train the model
    clf = LinearSVC()
    clf.fit(X_train, y_train)

    # Save the trained model
    try:
        with open('model.pkl', 'wb') as file:
            pickle.dump(clf, file)
        print("New model saved successfully.")
    except Exception as e:
        print(f"Error saving model: {e}")

    return clf

if __name__ == "__main__":
    train_and_save_model()