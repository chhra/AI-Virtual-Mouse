# import the packages
import cv2
import mediapipe as mp
import time
import math
import numpy as np

class handDetector():
    # set up default configurations through the constructor
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        # FIX: Removed trailing commas to keep these as raw bool, int, and float types
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
       
        
        self.mpHands = mp.solutions.hands
        # MediaPipe initializes correctly now that variables aren't hidden inside tuples
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon)
        self.mpDraw = mp.solutions.drawing_utils
       # stores the specific landmark ID numbers for the tips of fingers
        self.tipIds = [4, 8, 12, 16, 20]
   #it takes a raw frame from the webcam, converts the colors from BGR to RGB, and passes it to the AI tracking model
    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        
        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img
    
   # MediaPipe normally gives finger positions as raw decimals between 0.0 and 1.0 (relative to the screen size). 
   # This function loops through all 21 points and converts those decimals into real, pixel coordinates
   #  based on the camera's width and height
    def findPosition(self, img, handNo=0, draw= True):
         xList = []
         yList = []
         bbox = []
         self.lmList = []
         if self.results.multi_hand_landmarks:
          myHand= self.results.multi_hand_landmarks[handNo]
          
          for id, lm in enumerate(myHand.landmark):
               # print(id,lm)
                h, w, c = img.shape
                cx, cy = int(lm.x*w),  int(lm.y*h)
                xList.append(cx)
                yList.append(cy)

                #print(id, cx, cy)
                self.lmList.append([id, cx, cy])
                if draw:
                 cv2.circle(img, (cx,cy), 15,(255,0,255),cv2.FILLED)
          xmin, xmax = min(xList), max(xList)
          ymin, ymax = min(yList), max(yList)
          bbox = xmin, ymin, xmax, ymax
          if draw:
              cv2.rectangle(img, (xmin -20, ymin - 20), (xmax +20, ymax +20), (0,255,0),2)
         return self.lmList, bbox
    # This returns a list of five binary digits representing which fingers are extended
    def fingersUP(self):
        fingers = []
        
        # FIX: Safety check! If no hand is detected, return an empty list or skip
        if len(self.lmList) == 0:
            return [0, 0, 0, 0, 0]  # Returns all fingers down if no hand is on screen

        # Thumb (Using 'tipsIds' with the 's'!)
        if self.lmList[self.tipIds[0]][1] > self.lmList[self.tipIds[0]-1][1]:
            fingers.append(1)
        else:
            fingers.append(0)
            
        # 4 Fingers
        for id in range(1, 5):
            if self.lmList[self.tipIds[id]][2] < self.lmList[self.tipIds[id]-2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
                
        return fingers
    # It takes two landmark IDs and calculates the exact Euclidean straight-line distance between them using the mathematical formula
    def findDistance(self, p1, p2, img, draw=True, r=15, t=3):
        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]
        cx, cy = (x1 + x2) // 2, ( y1 + y2) // 2

        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), t)
            cv2.circle(img, (x1, y1), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x1, y1), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x1, y1), r, (0, 0, 255), cv2.FILLED)

        length = math.hypot(x2 - x1, y2 - y1)

        return length, img,  [x1, y1, x2, y2, cx, cy]





def main():
    pTime = 0
    cTime = 0
    # Create video object using the primary webcam
    cap = cv2.VideoCapture(0)
    detector = handDetector()
    
    # Run the webcam
    while True:
        success, img = cap.read()
        
        # If the camera didn't send a valid frame, don't try to process or display it
        if not success:
            print("Warning: Failed to grab camera frame. Checking connection...")
            continue
            
        img = detector.findHands(img)
        lmList = detector.findPosition(img)
        if len(lmList) !=0:
            print(len(lmList))


        
        # FIX: Indented the rendering step inside the loop so the video updates live
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, f"FPS: {int(fps)}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)
        cv2.imshow("Image", img)
        
        # Press 'q' on your keyboard to safely break out of the loop and close the window
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean cleanup operations when exiting
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()