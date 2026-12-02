import cv2


PHONE_CAMERA_URL = "http://10.136.36.87:8080/video"  # Replace with your phone camera URL


camera = cv2.VideoCapture(
    PHONE_CAMERA_URL
)


if not camera.isOpened():

    print("ERROR: Could not open phone camera.")

    exit()


print("Phone camera connected.")

print("Press Q to exit.")


while True:

    success, frame = camera.read()


    if not success:

        print("ERROR: Could not receive frame.")

        break


    cv2.imshow(
        "Phone Camera",
        frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


camera.release()

cv2.destroyAllWindows()

print("Phone camera stopped.")