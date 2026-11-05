import cv2 as cv
import numpy as np

def Nonee(x):
    pass

cv.namedWindow("HSV_values", cv.WINDOW_NORMAL)
cv.resizeWindow("HSV_values",500, 600)
cv.createTrackbar("H min", "HSV_values", 12, 179, Nonee)
cv.createTrackbar("H max", "HSV_values", 35,     179, Nonee)
cv.createTrackbar("S min", "HSV_values", 110, 255, Nonee)
cv.createTrackbar("S max", "HSV_values", 255, 255, Nonee)
cv.createTrackbar("V min", "HSV_values", 0, 255, Nonee)
cv.createTrackbar("V max", "HSV_values", 255, 255, Nonee)
cv.createTrackbar("Min area", "HSV_values", 39, 500, Nonee)
cv.createTrackbar("Max area", "HSV_values", 232, 500, Nonee)

video=cv.VideoCapture("Volleyball.mp4")

pause=False
starting_center=None

Yellowcount = []
Bluecounts = []

success, frame= video.read()
if not success:
    print("The frame has not loaded. Exiting")
cv.imshow("Video", frame)            
cv.waitKey(60)

for i in range(100):
    success, frame= video.read()
    if not success:
        print("The frame has not loaded. Exiting")


    imgHSV= cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    blue_mask = cv.inRange(imgHSV, np.array([95, 83, 0]), np.array([155, 116, 123]))
    yellow_mask = cv.inRange(imgHSV, np.array([13, 110, 0]), np.array([35, 255, 255]))
    y_contors, hierarchy = cv.findContours(yellow_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    Y= []
    for c in y_contors:
        if cv.contourArea(c) > 400:
            Y.append(c)
    b_contors, hierarchy = cv.findContours(blue_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    B= []
    for c in b_contors:
        if cv.contourArea(c) > 300:
            B.append(c)
    #print("len(B):", len(B), "len(Y):", len(Y))
    Yellowcount.append(len(Y) + 1)
    Bluecounts.append(len(B) + 1)

print("Brazil player counts per frame:", np.median(Yellowcount))
print("Argentina player counts per frame:", np.median(Bluecounts))
print("\n")

while video.isOpened():
    if not pause:
        success, frame= video.read()
        if not success:
            print("The frame has not loaded. Exiting")
            break


    h_min=cv.getTrackbarPos("H min", "HSV_values")
    h_max=cv.getTrackbarPos("H max", "HSV_values")
    s_min=cv.getTrackbarPos("S min", "HSV_values")
    s_max=cv.getTrackbarPos("S max", "HSV_values")
    v_min=cv.getTrackbarPos("V min", "HSV_values")
    v_max=cv.getTrackbarPos("V max", "HSV_values")
    min_area=cv.getTrackbarPos("Min area", "HSV_values")
    max_area=cv.getTrackbarPos("Max area", "HSV_values")


    lower=np.array([h_min, s_min, v_min])
    upper=np.array([h_max, s_max, v_max])

    imgHSV= cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask=cv.inRange(imgHSV, lower, upper)
    yellow_mask = mask.copy()
    y_contors, hierarchy = cv.findContours(yellow_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    Y= []
    for c in y_contors:
        if cv.contourArea(c) > 400:
            Y.append(c)

    jerseybloc_mask = np.zeros_like(yellow_mask)
    cv.drawContours(jerseybloc_mask, Y, -1, 255, thickness=-1)

    kernel_close = np.ones((15, 15), np.uint8)
    jerseybloc_mask = cv.morphologyEx(jerseybloc_mask, cv.MORPH_CLOSE, kernel_close)
    kernel_dilate = np.ones((41, 41), np.uint8) 
    jerseybloc_mask = cv.dilate(jerseybloc_mask, kernel_dilate)
    
    mask = cv.bitwise_and(mask, cv.bitwise_not(jerseybloc_mask))
    
    
    ignore_regions = [(465, 96, 60, 64)]  
    for (x, y, w, h) in ignore_regions:
        mask[y:y+h, x:x+w] = 0
    countor, hierarchy= cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if len(countor)!=0:
        for i in countor:
            if min_area < cv.contourArea(i) < max_area:
                x,y,w,h=cv.boundingRect(i)
                """perimeter=cv.arcLength(i, True)
                circularity= 4*np.pi*(cv.contourArea(i)/(perimeter*perimeter))"""

                aspect_ratio = float(w) / h
                if 0.85 < aspect_ratio < 1.15:  
                    cv.rectangle(frame, (x,y), (x+w, y+h), (0,0,255), 2)

                    current_center=(x+w//2, y+h//2)
                    if starting_center is not None:
                        cv.line(frame, starting_center, current_center, (0,255,0), 2)

                    starting_center= current_center
                
    cv.imshow("Video", frame)
    cv.imshow("Mask", mask)
    key=cv.waitKey(30)
    if key==ord("q"):
        break
    elif key==ord(" "):
        pause= not pause

video.release()
cv.destroyAllWindows()

    