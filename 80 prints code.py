import cv2
import numpy as np
import os
from tkinter import Tk, filedialog
from scipy.spatial.distance import directed_hausdorff

# Define fingerprint groups
finger_1_files = {'101_1.tif', '101_2.tif', '101_3.tif', '101_4.tif', '101_5.tif', '101_6.tif', '101_7.tif', '101_8.tif'}
finger_2_files = {'102_1.tif', '102_2.tif', '102_3.tif', '102_4.tif', '102_5.tif', '102_6.tif', '102_7.tif', '102_8.tif'}


def select_image():
    root = Tk()
    root.withdraw()
    return filedialog.askopenfilename()

def extract_features(image_path):
    """Extracts keypoints, descriptors, convex hull, and Delaunay triangulation points."""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None, None, None, None, None
    
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(image, None)
    
    if not keypoints:
        return None, None, None, None, None
    
    # Extract convex hull points
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    if len(points) < 3:
        return keypoints, descriptors, None, None, image
    
    hull = cv2.convexHull(points).squeeze()
    
    # Extract Delaunay Triangulation points
    rect = (0, 0, image.shape[1], image.shape[0])
    subdiv = cv2.Subdiv2D(rect)
    for p in points:
        subdiv.insert(tuple(p))
    triangles = np.array(subdiv.getTriangleList(), dtype=np.float32).reshape(-1, 3, 2)
    
    return keypoints, descriptors, hull, triangles, image

def hausdorff_distance(set1, set2):
    if set1 is None or set2 is None or len(set1) == 0 or len(set2) == 0:
        return float('inf')
    return max(directed_hausdorff(set1, set2)[0], directed_hausdorff(set2, set1)[0])

def match_fingerprints(desc1, desc2, hull1, hull2, triangles1, triangles2):
    """Matches fingerprints based on key descriptors, convex hull, and Delaunay triangulation."""
    if desc1 is None or desc2 is None:
        return 0, float('inf'), float('inf')
    
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    matches = flann.knnMatch(desc1, desc2, k=2)
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]
    
    hull_match = hausdorff_distance(hull1, hull2)
    triangle_match = hausdorff_distance(triangles1.reshape(-1, 2), triangles2.reshape(-1, 2))
    
    return len(good_matches), hull_match, triangle_match

def draw_convex_hull(image, hull):
    """Draws convex hull on the image."""
    image_copy = image.copy()
    if hull is not None:
        hull = hull.astype(int)
        for i in range(len(hull)):
            cv2.line(image_copy, tuple(hull[i-1]), tuple(hull[i]), (0, 255, 0), 2)
    return image_copy

def draw_delaunay(image, triangles):
    """Draws Delaunay triangulation on the image."""
    image_copy = image.copy()
    if triangles is not None:
        for t in triangles:
            pts = t.astype(np.int32)
            cv2.polylines(image_copy, [pts], isClosed=True, color=(255, 0, 0), thickness=1)
    return image_copy

def main():
    print("Select first fingerprint image")
    img1_path = select_image()
    print("Select second fingerprint image")
    img2_path = select_image()

    if not img1_path or not img2_path:
        print("Error: No image selected.")
        return

    file1 = os.path.basename(img1_path)
    file2 = os.path.basename(img2_path)

    keypoints1, desc1, hull1, triangles1, img1 = extract_features(img1_path)
    keypoints2, desc2, hull2, triangles2, img2 = extract_features(img2_path)

    if hull1 is None or hull2 is None or triangles1 is None or triangles2 is None:
        print("Error: Could not extract shape features from one or both images.")
        return

    # Compute Hausdorff distances
    hull_distance = hausdorff_distance(hull1, hull2)
    triangle_distance = hausdorff_distance(triangles1.reshape(-1, 2), triangles2.reshape(-1, 2))

    # Convert distances to similarity percentages
    max_hull_distance = 200.0
    max_triangle_distance = 300.0

    hull_similarity = max(0, 100 * (1 - hull_distance / max_hull_distance))
    triangle_similarity = max(0, 100 * (1 - triangle_distance / max_triangle_distance))

    # Final similarity score
    match_percentage = (hull_similarity + triangle_similarity) / 2
    print(f"Convex Hull Similarity: {hull_similarity:.2f}%")
    print(f"Delaunay Triangle Similarity: {triangle_similarity:.2f}%")
    print(f"Match Percentage: {match_percentage:.2f}%")

    if match_percentage >= 70:
        print("Matched")
    else:
        print("Mismatched")



    # ---- Visualization (always runs) ----
    # Draw keypoints
    img1_kp = cv2.drawKeypoints(img1, keypoints1, None, color=(0, 255, 0))
    img2_kp = cv2.drawKeypoints(img2, keypoints2, None, color=(0, 255, 0))

    # Draw convex hull
    img1_hull = draw_convex_hull(img1_kp, hull1)
    img2_hull = draw_convex_hull(img2_kp, hull2)

    # Draw triangulation
    img1_tri = draw_delaunay(img1_kp, triangles1)
    img2_tri = draw_delaunay(img2_kp, triangles2)

    # Draw fingerprint comparison
    img_matches = cv2.drawMatches(img1, keypoints1, img2, keypoints2, [], None,
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # Show results in separate windows
    cv2.imshow("Fingerprint 1 Convex Hull", img1_hull)
    cv2.imshow("Fingerprint 2 Convex Hull", img2_hull)

    cv2.imshow("Fingerprint 1 Triangulation", img1_tri)
    cv2.imshow("Fingerprint 2 Triangulation", img2_tri)

    cv2.imshow("Fingerprint Comparison", img_matches)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
