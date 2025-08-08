import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

# Load image
image_path = "your_image.jpg"
img = cv2.imread(image_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Edge detection
edges = cv2.Canny(gray, 50, 150, apertureSize=3)

# Hough Line Transform
lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)

if lines is not None:
    # Take the first line found
    rho, theta = lines[0][0]

    # Convert from radians to degrees
    angle_deg = (theta * 180 / np.pi) - 90

    print(f"Detected angle: {angle_deg:.2f}°")

    # Draw the detected line
    a = np.cos(theta)
    b = np.sin(theta)
    x0 = a * rho
    y0 = b * rho
    x1 = int(x0 + 1000 * (-b))
    y1 = int(y0 + 1000 * (a))
    x2 = int(x0 - 1000 * (-b))
    y2 = int(y0 - 1000 * (a))

    img_line = img.copy()
    cv2.line(img_line, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Plot with matplotlib
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(img_line, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected Angle: {angle_deg:.2f}°")
    plt.axis("off")
    plt.show()
else:
    print("No lines detected.")
