# import the packages
import cv2
import mediapipe as mp
import time

# create video object using the primary webcam
cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands(False)
mpDraw = mp.solutions.drawing_utils

pTime = 0
cTime = 0

#run the webcam
while True:
    success, img = cap.read()
    # If the camera didn't send a valid frame, don't try to display it
    if not success:
        print("Warning: Failed to grab camera frame. Checking connection...")
        continue

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    #print(results.multi_hand_landmarks)
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            # get the position of hand in rt
            for id, lm in enumerate(handLms.landmark):
               # print(id,lm)
                h, w, c = img.shape
                cx, cy = int(lm.x*w),  int(lm.y*h)
                print(id, cx, cy)
                #if id==4:
                cv2.circle(img, (cx,cy), 15,(255,0,255),cv2.FILLED)
           # draw a circle on the landmarks
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)


    cTime = time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime

    cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_PLAIN,3, (255,0,255),3)

    cv2.imshow("Image", img)
   # Press 'q' on your keyboard to safely break out of the loop and close the window
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break