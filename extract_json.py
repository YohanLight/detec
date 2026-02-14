import cv2
import json
from paddleocr import PaddleOCR

def extract_text_to_json(image_path, output_json_path='output.json'):
    # Force CPU usage
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    
    # Initialize OCR model
    # uses 'en' for English. If you need other languages, change lang='ml' etc.
    # enable_mkldnn=False to avoid PIR error on CPU
    ocr = PaddleOCR(lang='en', enable_mkldnn=False)
    
    # Load image with cv2
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")

    # Run OCR on the image
    # removed cls=True as it caused errors
    result = ocr.ocr(img)
    print(f"DEBUG: Result type: {type(result)}")
    print(f"DEBUG: Result content: {result}")
    
    extracted_data = []
    
    # Result structure varies by version. 
    # Usually: [ [ [box, (text, score)], ... ] ] for one image
    # But PaddleX format is: [{'rec_texts': [...], 'rec_scores': [...], 'rec_boxes': [...]}]
    if result:
        # Check if result[0] is None (common if no text found)
        if result[0] is None:
            print("No text found in image.")
            return []
            
        data = result[0]
        if isinstance(data, dict):
            print("Detected PaddleX dict format")
            print(f"Keys: {data.keys()}")
            
            # Extract lists
            texts = data.get('rec_texts', [])
            scores = data.get('rec_scores', [])
            boxes = data.get('rec_boxes', [])
            
            # Convert numpy boxes to list
            if hasattr(boxes, 'tolist'):
                boxes = boxes.tolist()
            
            # Zip and iterate
            for i in range(len(texts)):
                text = texts[i]
                score = scores[i] if i < len(scores) else 0.0
                box = boxes[i] if i < len(boxes) else []
                
                extracted_data.append({
                    "text": text,
                    "confidence": float(score),
                    "box": box
                })
                
        else:
            # Handle case where result is standard list of lists
            lines = data if isinstance(data, list) else result
            
            for line in lines:
                # line structure: [box, (text, score)]
                if len(line) >= 2 and isinstance(line[1], tuple):
                    box = line[0]
                    text = line[1][0]
                    score = line[1][1]
                    
                    extracted_data.append({
                        "text": text,
                        "confidence": float(score),
                        "box": box
                    })
                else:
                    print(f"Unexpected line structure: {line}")
            
    # Save to JSON file
    with open(output_json_path, 'w', encoding='utf-8') as f:
        # Use a custom encoder for numpy types if any remain
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if hasattr(obj, 'tolist'):
                    return obj.tolist()
                import numpy as np
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super(NumpyEncoder, self).default(obj)
                
        json.dump(extracted_data, f, ensure_ascii=False, indent=4, cls=NumpyEncoder)
        
    print(f"Extraction complete. Data saved to {output_json_path}")
    return extracted_data

if __name__ == "__main__":
    image_file = 'Screenshot_1.png'
    try:
        data = extract_text_to_json(image_file)
        # Print a preview of the JSON
        print(json.dumps(data[:3], indent=2)) # Run 2-3 items as preview
    except Exception as e:
        print(f"An error occurred: {e}")
