
import cv2


def load_image(image_path):
    """
    Load an image from its path.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Cannot load image: {image_path}"
        )

    return image


def convert_to_gray(image):
    """
    Convert a color image into grayscale.
    """

    if image is None:
        raise ValueError("The input image is empty.")

    if len(image.shape) == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


def create_sift(nfeatures=0):
    """
    Create the SIFT detector.

    nfeatures=0 means that SIFT does not impose
    a maximum number of features.
    """

    return cv2.SIFT_create(
        nfeatures=nfeatures
    )


def extract_features(image, sift=None):
    """
    Extract keypoints and descriptors using SIFT.
    """

    gray_image = convert_to_gray(image)

    if sift is None:
        sift = create_sift()

    keypoints, descriptors = sift.detectAndCompute(
        gray_image,
        None
    )

    return keypoints, descriptors


def extract_features_from_path(image_path, sift=None):
    """
    Load an image and extract its SIFT features.
    """

    image = load_image(image_path)

    keypoints, descriptors = extract_features(
        image,
        sift
    )

    return image, keypoints, descriptors
