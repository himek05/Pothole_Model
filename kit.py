from ultralytics import YOLO
import cv2


model = YOLO("./weights/best.pt")

img = cv2.imread("./images/22.jpg")

PPI = 96   

results = model(img)

for r in results[0].boxes:
    x1, y1, x2, y2 = map(int, r.xyxy[0])  
    length_px = x2 - x1   
    width_px  = y2 - y1   


    length_inch = length_px / PPI
    width_inch  = width_px / PPI

    print(f"Pothole Length: {length_inch:.2f} in, Width: {width_inch:.2f} in")

    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
    cv2.putText(img, f"L:{length_inch:.2f}in W:{width_inch:.2f}in", (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)


cv2.imwrite("output.jpg", img)
cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
