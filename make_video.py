import cv2
from read_video import get_video_info

def write_video(cap, output_path):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    frame_width, frame_height, fps, frame_count = get_video_info(cap)
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    frame_index = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        out.write(frame)
        frame_index += 1

    # Release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()