import cv2
import numpy as np
from typing import List, Tuple, Dict
import time

class UIElementDetector:
    
    def __init__(self, min_area: int = 100, max_area: int = None):

        self.min_area = min_area
        self.max_area = max_area

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)

        return enhanced

    def detect_edges(self, image: np.ndarray) -> np.ndarray:

        edges1 = cv2.Canny(image, 50, 150)
        edges2 = cv2.Canny(image, 30, 100)

        
        edges = cv2.bitwise_or(edges1, edges2)

        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        return edges

    def find_contours(self, edges: np.ndarray) -> List[np.ndarray]:

        contours, hierarchy = cv2.findContours(
            edges,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )
        return contours, hierarchy

    def filter_contours(self, contours: List[np.ndarray],
                        image_shape: Tuple[int, int]) -> List[Dict]:

        elements = []
        img_area = image_shape[0] * image_shape[1]
        max_area = self.max_area or img_area * 0.8

        for contour in contours:
            
            area = cv2.contourArea(contour)

           
            if area < self.min_area or area > max_area:
                continue

           
            x, y, w, h = cv2.boundingRect(contour)

         
            aspect_ratio = float(w) / h if h > 0 else 0
            if aspect_ratio > 20 or aspect_ratio < 0.05:
                continue

           
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)


            epsilon = 0.02 * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)

            elements.append({
                'bbox': (x, y, w, h),
                'area': area,
                'contour': contour,
                'approx': approx,
                'circularity': circularity,
                'aspect_ratio': aspect_ratio,
                'corners': len(approx)
            })

        return elements

    def merge_overlapping(self, elements: List[Dict],
                          iou_threshold: float = 0.5) -> List[Dict]:

        if len(elements) == 0:
            return []

        
        elements = sorted(elements, key=lambda x: x['area'], reverse=True)

        keep = []
        while len(elements) > 0:
            current = elements.pop(0)
            keep.append(current)

            
            filtered = []
            for elem in elements:
                iou = self._calculate_iou(current['bbox'], elem['bbox'])
                if iou < iou_threshold:
                    filtered.append(elem)

            elements = filtered

        return keep

    def merge_nearby_boxes(self, elements: List[Dict],
                           distance_threshold: int = 20) -> List[Dict]:

        if len(elements) == 0:
            return []

        
        elements = [elem.copy() for elem in elements]
        
        merged = True
        while merged:
            merged = False
            new_elements = []
            used = [False] * len(elements)
            
            for i in range(len(elements)):
                if used[i]:
                    continue
                    
                current = elements[i]
                x1, y1, w1, h1 = current['bbox']
                
                
                to_merge = [current]
                used[i] = True
                
                for j in range(i + 1, len(elements)):
                    if used[j]:
                        continue
                    
                    other = elements[j]
                    distance = self._calculate_box_distance(current['bbox'], other['bbox'])
                    
                    if distance <= distance_threshold:
                        to_merge.append(other)
                        used[j] = True
                        merged = True
                
                
                if len(to_merge) > 1:
                    merged_elem = self._merge_elements(to_merge)
                    new_elements.append(merged_elem)
                else:
                    new_elements.append(current)
            
            elements = new_elements
        
        return elements

    def _calculate_box_distance(self, bbox1: Tuple, bbox2: Tuple) -> float:

        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        

        left1, right1 = x1, x1 + w1
        top1, bottom1 = y1, y1 + h1
        left2, right2 = x2, x2 + w2
        top2, bottom2 = y2, y2 + h2
        
        
        horizontal_gap = max(0, max(left1, left2) - min(right1, right2))
        vertical_gap = max(0, max(top1, top2) - min(bottom1, bottom2))
        
        
        if horizontal_gap == 0 and vertical_gap == 0:
            return 0
        
        
        return np.sqrt(horizontal_gap ** 2 + vertical_gap ** 2)

    def _merge_elements(self, elements: List[Dict]) -> Dict:

        min_x = min(elem['bbox'][0] for elem in elements)
        min_y = min(elem['bbox'][1] for elem in elements)
        max_x = max(elem['bbox'][0] + elem['bbox'][2] for elem in elements)
        max_y = max(elem['bbox'][1] + elem['bbox'][3] for elem in elements)
        
        new_w = max_x - min_x
        new_h = max_y - min_y
        new_area = new_w * new_h
        
        
        largest_elem = max(elements, key=lambda x: x['area'])
        
        
        new_contour = np.array([
            [[min_x, min_y]],
            [[max_x, min_y]],
            [[max_x, max_y]],
            [[min_x, max_y]]
        ], dtype=np.int32)
        
        return {
            'bbox': (min_x, min_y, new_w, new_h),
            'area': new_area,
            'contour': new_contour,
            'approx': new_contour,
            'circularity': 0.785,  
            'aspect_ratio': float(new_w) / new_h if new_h > 0 else 1.0,
            'corners': 4
        }

    def _calculate_iou(self, bbox1: Tuple, bbox2: Tuple) -> float:
        
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection = (x_right - x_left) * (y_bottom - y_top)
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

    def classify_elements(self, elements: List[Dict]) -> List[Dict]:

        for elem in elements:
            aspect_ratio = elem['aspect_ratio']
            circularity = elem['circularity']
            corners = elem['corners']

            
            if circularity > 0.8:
                elem['type'] = 'circle'
            elif corners == 4 and 0.8 < aspect_ratio < 1.2:
                elem['type'] = 'square'
            elif corners == 4:
                elem['type'] = 'rectangle'
            elif aspect_ratio > 5:
                elem['type'] = 'line'
            elif corners == 3:
                elem['type'] = 'triangle'
            else:
                elem['type'] = 'polygon'

        return elements

    def detect(self, image: np.ndarray,
               merge_overlap: bool = True,
               merge_nearby: bool = True,
               nearby_distance: int = 20) -> List[Dict]:

        processed = self.preprocess_image(image)

       
        edges = self.detect_edges(processed)

       
        contours, hierarchy = self.find_contours(edges)

       
        elements = self.filter_contours(contours, image.shape[:2])

       
        if merge_overlap:
            elements = self.merge_overlapping(elements)

       
        if merge_nearby:
            elements = self.merge_nearby_boxes(elements, distance_threshold=nearby_distance)

        
        elements = self.classify_elements(elements)

        return elements

    def generate_dense_patch_labels(self, image: np.ndarray, 
                                     resized_h: int, resized_w: int,
                                     patch_size: int = 28,
                                     nearby_distance: int = 20) -> np.ndarray:

        ori_h, ori_w = image.shape[:2]
        
       
        scale_x = resized_w / ori_w
        scale_y = resized_h / ori_h
        
        
        patch_rows = resized_h // patch_size
        patch_cols = resized_w // patch_size
        
        
        dense_map = np.full((patch_rows, patch_cols), -1, dtype=np.int32)
        
        
        elements = self.detect(image, merge_overlap=True, merge_nearby=True, 
                              nearby_distance=nearby_distance)
        
        if len(elements) == 0:
            return dense_map
        

        patch_x_starts = np.arange(patch_cols) * patch_size
        patch_x_ends = patch_x_starts + patch_size
        patch_y_starts = np.arange(patch_rows) * patch_size
        patch_y_ends = patch_y_starts + patch_size
        
        
        for elem in elements:
            x, y, w, h = elem['bbox']
            
            
            x_min_resized = x * scale_x
            y_min_resized = y * scale_y
            x_max_resized = (x + w) * scale_x
            y_max_resized = (y + h) * scale_y
            
            
            col_start = max(0, int(x_min_resized // patch_size))
            col_end = min(patch_cols, int(np.ceil(x_max_resized / patch_size)))
            row_start = max(0, int(y_min_resized // patch_size))
            row_end = min(patch_rows, int(np.ceil(y_max_resized / patch_size)))
            
            
            for row in range(row_start, row_end):
                for col in range(col_start, col_end):
                    
                    is_border = False
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = row + dr, col + dc
                        
                        if not (row_start <= nr < row_end and col_start <= nc < col_end):
                            is_border = True
                            break
                    
                    if is_border and dense_map[row, col] == -1:
                        dense_map[row, col] = 1
        
        return dense_map

    def generate_dense_patch_labels_fast(self, image: np.ndarray, 
                                          resized_h: int, resized_w: int,
                                          patch_size: int = 28,
                                          nearby_distance: int = 20) -> np.ndarray:

        ori_h, ori_w = image.shape[:2]
        scale_x = resized_w / ori_w
        scale_y = resized_h / ori_h
        
        patch_rows = resized_h // patch_size
        patch_cols = resized_w // patch_size
        
        dense_map = np.full((patch_rows, patch_cols), -1, dtype=np.int32)
        
        
        elements = self.detect(image, merge_overlap=True, merge_nearby=True,
                              nearby_distance=nearby_distance)
        
        if len(elements) == 0:
            return dense_map
        
        
        for elem in elements:
            x, y, w, h = elem['bbox']
            
            x_min_resized = x * scale_x
            y_min_resized = y * scale_y
            x_max_resized = (x + w) * scale_x
            y_max_resized = (y + h) * scale_y
            
            col_start = max(0, int(x_min_resized // patch_size))
            col_end = min(patch_cols, int(np.ceil(x_max_resized / patch_size)))
            row_start = max(0, int(y_min_resized // patch_size))
            row_end = min(patch_rows, int(np.ceil(y_max_resized / patch_size)))
            
            
            dense_map[row_start:row_end, col_start:col_end] = 1
        
        return dense_map

    def visualize(self, image: np.ndarray, elements: List[Dict],
                  show_labels: bool = True) -> np.ndarray:

        result = image.copy()

        for i, elem in enumerate(elements):
            x, y, w, h = elem['bbox']


            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)

            
            cv2.drawContours(result, [elem['contour']], -1, (255, 0, 0), 1)

            if show_labels:
                
                label = f"{i}: {elem.get('type', 'unknown')}"
                cv2.putText(result, label, (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        return result



if __name__ == "__main__":


    detector = UIElementDetector(min_area=200, max_area=50000)

    image = cv2.imread('demo.png')

    if image is not None:
        
        elements = detector.detect(image,nearby_distance=20)


        for i, elem in enumerate(elements):
            x, y, w, h = elem['bbox']


        result = detector.visualize(image, elements)


        cv2.imwrite('detection_result.png', result)
        
    else:
        print("error")
