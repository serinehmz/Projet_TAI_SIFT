import cv2


def load_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Cannot load image: {image_path}"
        )

    return image


def convert_to_gray(image):
    if image is None:
        raise ValueError("The input image is empty.")

    if len(image.shape) == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


def create_sift(nfeatures=0):
    return cv2.SIFT_create(
        nfeatures=nfeatures
    )


def extract_features(image, sift=None):
    gray_image = convert_to_gray(image)

    if sift is None:
        sift = create_sift()

    # Comme dans le TP6 : 1) détection des points clés
    keypoints = sift.detect(gray_image, None)

    # 2) calcul des descripteurs
    keypoints, descriptors = sift.compute(gray_image, keypoints)

    return keypoints, descriptors


def extract_features_from_path(image_path, sift=None):
    image = load_image(image_path)

    keypoints, descriptors = extract_features(
        image,
        sift
    )

    return image, keypoints, descriptors