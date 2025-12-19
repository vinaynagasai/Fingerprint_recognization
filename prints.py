def main():
    print("Select first fingerprint image")
    img1_path = select_image()
    print("Select second fingerprint image")
    img2_path = select_image()

    if not img1_path or not img2_path:
        print("Error: No image selected.")
        return

    # Check if both selected files are the same
    file1 = os.path.basename(img1_path)
    file2 = os.path.basename(img2_path)

    if os.path.abspath(img1_path) == os.path.abspath(img2_path):
        print(f"Matched: The selected fingerprints are the same file ({file1}).")
        return  # Exit the function if the fingerprints are the same

    # Continue with feature extraction if the fingerprints are not the same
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

    # Draw keypoints
    img1_kp = cv2.drawKeypoints(img1, keypoints1, None, color=(0, 255, 0))
    img2_kp = cv2.drawKeypoints(img2, keypoints2, None, color=(0, 255, 0))

    # Draw convex hull
    img1_hull = draw_convex_hull(img1_kp, hull1)
    img2_hull = draw_convex_hull(img2_kp, hull2)

    # Draw triangulation separately
    img1_tri = draw_delaunay(img1_kp, triangles1)
    img2_tri = draw_delaunay(img2_kp, triangles2)

    # Draw fingerprint comparison
    img_matches = cv2.drawMatches(img1, keypoints1, img2, keypoints2, [], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # Show results in separate windows
    cv2.imshow("Fingerprint 1 Convex Hull", img1_hull)
    cv2.imshow("Fingerprint 2 Convex Hull", img2_hull)
    cv2.imshow("Fingerprint 1 Triangulation", img1_tri)
    cv2.imshow("Fingerprint 2 Triangulation", img2_tri)
    cv2.imshow("Fingerprint Comparison", img_matches)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
