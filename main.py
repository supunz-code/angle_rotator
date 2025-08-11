import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional


def load_image(path: str) -> np.ndarray:
    """
    Load an image in BGR format (as OpenCV uses).
    Raises FileNotFoundError if the image can't be read.
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {path}")
    return img


def detect_dominant_line_angle(
    img_bgr: np.ndarray,
    canny_threshold1: int = 50,
    canny_threshold2: int = 150,
    canny_aperture: int = 3,
    hough_rho: float = 1.0,
    hough_theta: float = np.pi / 180,
    hough_threshold: int = 150,
    angle_offset_deg: float = -90.0,
) -> Tuple[Optional[float], Optional[Tuple[float, float]], np.ndarray, np.ndarray]:
    """
    Detect the dominant line in an image using HoughLines and return its angle.

    Returns:
        angle_deg: The detected angle in degrees (None if no lines).
        line_polar: (rho, theta) for the detected line (None if no lines).
        gray: Grayscale image used for edges.
        edges: Edge image (Canny) used for Hough transform.

    Notes:
        - angle_deg is computed as theta(deg) + angle_offset_deg.
        - By default, angle_offset_deg=-90 to match the original script.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, canny_threshold1, canny_threshold2, apertureSize=canny_aperture)
    lines = cv2.HoughLines(edges, hough_rho, hough_theta, hough_threshold)

    if lines is None or len(lines) == 0:
        return None, None, gray, edges

    # Strategy: take the first detected line (consistent with your script)
    rho, theta = lines[0][0]
    angle_deg = (theta * 180.0 / np.pi) + angle_offset_deg
    return angle_deg, (rho, theta), gray, edges


def draw_hough_line(
    img_bgr: np.ndarray,
    rho: float,
    theta: float,
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw an infinite Hough line defined by (rho, theta) onto a copy of img_bgr.
    """
    a = np.cos(theta)
    b = np.sin(theta)
    x0 = a * rho
    y0 = b * rho
    # Two far points to approximate an infinite line across the image
    x1 = int(x0 + 1000 * (-b))
    y1 = int(y0 + 1000 * (a))
    x2 = int(x0 - 1000 * (-b))
    y2 = int(y0 - 1000 * (a))

    out = img_bgr.copy()
    cv2.line(out, (x1, y1), (x2, y2), color, thickness)
    return out


def show_image_matplotlib(img_bgr: np.ndarray, title: str = "", show_axis: bool = False) -> None:
    """
    Display a BGR image using matplotlib (converted to RGB).
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 6))
    plt.imshow(img_rgb)
    plt.title(title)
    if not show_axis:
        plt.axis("off")
    plt.show()


def process_image_and_plot(
    image_path: str,
    **detect_kwargs,
) -> Optional[float]:
    """
    Convenience wrapper:
      - loads image,
      - detects angle & line,
      - draws the line,
      - plots the result.
    Returns the detected angle (or None if not found).
    """
    img = load_image(image_path)
    angle_deg, line_polar, _, _ = detect_dominant_line_angle(img, **detect_kwargs)

    if angle_deg is None or line_polar is None:
        print("No lines detected.")
        return None

    rho, theta = line_polar
    img_line = draw_hough_line(img, rho, theta)
    show_image_matplotlib(img_line, title=f"Detected Angle: {angle_deg:.2f}°")
    print(f"Detected angle: {angle_deg:.2f}°")
    return angle_deg


# Example usage:
if __name__ == "__main__":
    # Replace with your file path
    angle = process_image_and_plot("your_image.jpg")
