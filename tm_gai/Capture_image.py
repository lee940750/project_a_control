from pathlib import Path
import cv2

CALIB_IMG_DIR = Path('./gai_parameter/calibration_images')
CALIB_IMG_DIR.mkdir(parents=True, exist_ok=True)

window_name = 'Capture Calibration Image'
# cv2.namedWindow(window_name,cv2.WINDOW_FULLSCREEN)

CAMERA_ID = 0

def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    i=0

    while True:
        ret, frame = cap.read()

        if ret:
            frame_show = frame.copy()
            frame_show = cv2.putText(frame_show, "Press C to capture image, Press Q to exit.", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (36,12,255), 2)


            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                i +=1
                cv2.imwrite(str(CALIB_IMG_DIR / f'pic_{i}.png'),frame)
            elif key == ord('q'):
                print('===================Capture========================')
                break
            cv2.imshow(window_name,frame_show)
        else:
            break

    cap.release()
    cv2.destroyAllWindows()
    return

if __name__ == '__main__':
    main()