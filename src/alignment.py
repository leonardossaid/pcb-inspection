"""Template-based PCB alignment using ORB features and RANSAC homography."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert 2D grayscale, 3-channel BGR, or 4-channel BGRA image to 2D uint8 grayscale."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty numpy array.")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


class TemplateAligner:
    """Aligns sample PCB images onto the golden reference coordinate frame.

    Pipeline:
        1. ORB keypoint detection and binary descriptor extraction
        2. Brute-force Hamming kNN matching (k=2) + Lowe's ratio test (0.75)
        3. Homography estimation with RANSAC
        4. Perspective warp onto reference image dimensions
    """

    def __init__(
        self,
        reference_bgr: np.ndarray,
        n_features: int = 2500,
        ratio_thresh: float = 0.75,
        min_good_matches: int = 10,
        ransac_reproj_thresh: float = 5.0,
        min_inliers: int = 8,
    ) -> None:
        if not isinstance(reference_bgr, np.ndarray) or reference_bgr.size == 0:
            raise ValueError("reference_bgr must be a non-empty numpy array.")
        if not (0.0 < ratio_thresh < 1.0):
            raise ValueError("ratio_thresh must be between 0 and 1.")

        self.reference_bgr = reference_bgr.copy()
        self.ref_h, self.ref_w = reference_bgr.shape[:2]
        self.ratio_thresh = ratio_thresh
        self.min_good_matches = max(4, min_good_matches)
        self.ransac_reproj_thresh = ransac_reproj_thresh
        self.min_inliers = max(4, min_inliers)

        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        ref_gray = _to_gray(self.reference_bgr)
        self.ref_keypoints, self.ref_descriptors = self.orb.detectAndCompute(ref_gray, None)

    @classmethod
    def from_file(cls, golden_image_path: str | Path, **kwargs: float | int) -> TemplateAligner:
        """Load reference BGR image from disk and build a TemplateAligner."""
        path = Path(golden_image_path)
        reference_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if reference_bgr is None:
            raise FileNotFoundError(f"Unable to read golden reference image at: {path}")
        return cls(reference_bgr=reference_bgr, **kwargs)  # type: ignore[arg-type]

    def _fallback_frame(self, target_bgr: np.ndarray) -> np.ndarray:
        """Return target image resized to reference dimensions when alignment fails."""
        if target_bgr.shape[:2] == (self.ref_h, self.ref_w):
            return target_bgr.copy()
        return cv2.resize(target_bgr, (self.ref_w, self.ref_h), interpolation=cv2.INTER_LINEAR)

    def align(self, target_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
        """Align target_bgr to reference frame.

        Returns:
            Tuple of (aligned_bgr, aligned_ok). When alignment cannot be reliably
            estimated, returns a resized fallback image and aligned_ok=False.
        """
        target_gray = _to_gray(target_bgr)

        if (
            self.ref_descriptors is None
            or self.ref_keypoints is None
            or len(self.ref_keypoints) < self.min_good_matches
        ):
            return self._fallback_frame(target_bgr), False

        keypoints, descriptors = self.orb.detectAndCompute(target_gray, None)
        if descriptors is None or keypoints is None or len(keypoints) < self.min_good_matches:
            return self._fallback_frame(target_bgr), False

        knn_matches = self.matcher.knnMatch(descriptors, self.ref_descriptors, k=2)

        good_matches: list[cv2.DMatch] = []
        for match_pair in knn_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.ratio_thresh * n.distance:
                    good_matches.append(m)

        if len(good_matches) < self.min_good_matches:
            return self._fallback_frame(target_bgr), False

        src_pts = np.float32([keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([self.ref_keypoints[m.trainIdx].pt for m in good_matches]).reshape(
            -1, 1, 2
        )

        homography, inlier_mask = cv2.findHomography(
            src_pts,
            dst_pts,
            cv2.RANSAC,
            self.ransac_reproj_thresh,
        )

        if homography is None or inlier_mask is None:
            return self._fallback_frame(target_bgr), False

        inlier_count = int(inlier_mask.ravel().sum())
        if inlier_count < self.min_inliers:
            return self._fallback_frame(target_bgr), False

        if not np.all(np.isfinite(homography)):
            return self._fallback_frame(target_bgr), False

        det = abs(float(np.linalg.det(homography[:2, :2])))
        if det < 1e-6 or det > 1e6:
            return self._fallback_frame(target_bgr), False

        aligned_bgr = cv2.warpPerspective(
            target_bgr,
            homography,
            (self.ref_w, self.ref_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        return aligned_bgr, True
