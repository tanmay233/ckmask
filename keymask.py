import cv2, numpy as np, os
from PIL import Image, ImageDraw, ImageFont

def get_straight_scan(image):
    # Resize for faster detection
    ratio = image.shape[0] / 500.0
    h_small, w_small = 500, int(image.shape[1] / ratio)
    gray = cv2.cvtColor(cv2.resize(image, (w_small, h_small)), cv2.COLOR_BGR2GRAY)
    edged = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 75, 200)

    # Find Check Contour
    cnts = sorted(cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea, reverse=True)[:5]
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(c) > (h_small * w_small * 0.2):
            # Order Points: TL, TR, BR, BL
            pts = approx.reshape(4, 2) * ratio
            rect = np.zeros((4, 2), dtype="float32")
            s, d = pts.sum(axis=1), np.diff(pts, axis=1)
            rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
            rect[1], rect[3] = pts[np.argmin(d)], pts[np.argmax(d)]
            
            # Perspective Transform
            (tl, tr, br, bl) = rect
            w = max(int(np.linalg.norm(br-bl)), int(np.linalg.norm(tr-tl)))
            h = max(int(np.linalg.norm(tr-br)), int(np.linalg.norm(tl-bl)))
            return cv2.warpPerspective(image, cv2.getPerspectiveTransform(rect, np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")), (w, h))
    return image 

def process_check(img_path, name="Tanmay", out_dir="temp"):
    if not os.path.exists(out_dir): os.makedirs(out_dir)
    img = cv2.imread(img_path)
    if img is None: return print(f"Image {img_path} not found.")

    # STAGE 1: Extraction
    scan = get_straight_scan(img)
    cv2.imwrite(f"{out_dir}/1_extracted.jpg", scan) 

    # STAGE 2: Rotation 
    if scan.shape[0] > scan.shape[1]: 
        scan = cv2.rotate(scan, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(f"{out_dir}/2_rotated.jpg", scan) 
    
    # STAGE 3: Masking (Refined Position)
    h, w = scan.shape[:2]
    
    # --- ADJUSTED DIMENSIONS ---
    # mx (Left): 4% - Moved LEFT to cover start of name
    # my (Top): 12% - Moved UP slightly (was 13%)
    # mw (Width): 30% - Increased WIDTH to cover full name length (was 25%)
    # mh (Height): 5% - Kept same (single line height)
    mx, my, mw, mh = int(w*0.04), int(h*0.12), int(w*0.30), int(h*0.05)

    # Median Color Masking
    bg = np.median(scan[my:my+mh, mx:mx+mw], axis=(0,1)).astype(int)
    
    masked_img = scan.copy()
    cv2.rectangle(masked_img, (mx, my), (mx+mw, my+mh), (int(bg[0]), int(bg[1]), int(bg[2])), -1)
    cv2.imwrite(f"{out_dir}/3_masked.jpg", masked_img)

    # STAGE 4: Text Overlay
    pil_img = Image.fromarray(cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    
    # Font Size: 3.5% of document height
    try: font = ImageFont.truetype("arial.ttf", int(h * 0.035))
    except: font = ImageFont.load_default()
    
    # Center text
    bbox = draw.textbbox((0, 0), name, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    text_x = mx + 5 
    text_y = my + (mh - text_height) // 2 - 4 
    
    draw.text((text_x, text_y), name, font=font, fill=(30, 30, 90))

    # Save Final
    final_output = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"{out_dir}/4_final_output_keycheck.jpg", final_output)
    
    print(f"Processing Complete. Mask shifted Left and Up. Check '{out_dir}' folder.")

# --- RUN ---
process_check('keycheck1.jpeg', 'Tanmay')
# process_check('rotate.png', 'Example Name last')