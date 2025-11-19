import cv2
import os

# ==============================================================================
# --- ⬇️ --- CONFIGURE YOUR SETTINGS HERE --- ⬇️ ---
# ==============================================================================
# 1. Path to the NEW video file you want to extract frames from.
VIDEO_PATH = "guevarra (2).mp4"  # Change this to your new video's name

# 2. The name of the folder where the images will be saved.
#    This should be the SAME name as your existing folder.
OUTPUT_FOLDER_NAME = "Guevarra" # Change this to your name

# 3. The maximum number of NEW images you want to save in this session.
MAX_IMAGES_TO_SAVE = 1000 # Add N more images, for example. You can change this as you like.
# ==============================================================================


# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
# Do not change the code below this line.
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---

DATABASE_PATH = "Known_Faces"
output_dir = os.path.join(DATABASE_PATH, OUTPUT_FOLDER_NAME)
start_index = 1

# --- NEW INTELLIGENT LOGIC ---
# Check if the directory already exists to determine the starting file number.
if os.path.exists(output_dir):
    print(f"ℹ️ Folder '{output_dir}' already exists.")
    highest_num = 0
    # Loop through all files in the directory to find the highest number
    for filename in os.listdir(output_dir):
        # We only care about jpg files that follow our naming convention
        if filename.startswith(OUTPUT_FOLDER_NAME) and filename.endswith(".jpg"):
            try:
                # Extract the number part of the filename
                # e.g., "Your_Name_20.jpg" -> "20"
                num_str = filename.split('.')[0].split('_')[-1]
                num = int(num_str)
                if num > highest_num:
                    highest_num = num
            except ValueError:
                # Ignore files that don't end with a number, like "Your_Name.jpg"
                continue
    
    start_index = highest_num + 1
    print(f"✅ Found last image number: {highest_num}. New images will start from index {start_index}.")
else:
    # If the folder is new, we create it and start numbering from 1.
    os.makedirs(output_dir)
    print(f"✅ New directory created: {output_dir}")
    start_index = 1
# --- END OF NEW LOGIC ---

# Load the pre-trained face detector
face_cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
face_cascade = cv2.CascadeClassifier(face_cascade_path)

# Open the video file
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ ERROR: Could not open video file: {VIDEO_PATH}")
    exit()

images_saved_this_session = 0
frame_count = 0
frame_interval = 5

print("🚀 Starting frame extraction to ADD to existing dataset...")

while images_saved_this_session < MAX_IMAGES_TO_SAVE:
    ret, frame = cap.read()
    if not ret:
        print("ℹ️ End of video reached.")
        break

    if frame_count % frame_interval == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

        if len(faces) == 1:
            # The filename now uses the smart start_index
            current_image_number = start_index + images_saved_this_session
            img_name = f"{OUTPUT_FOLDER_NAME}_{current_image_number}.jpg"
            img_path = os.path.join(output_dir, img_name)
            
            cv2.imwrite(img_path, frame)
            
            print(f"✅ Saved {img_name} ({images_saved_this_session + 1}/{MAX_IMAGES_TO_SAVE})")
            images_saved_this_session += 1

    frame_count += 1

# Clean up
cap.release()
print(f"\n🎉 Success! Finished adding {images_saved_this_session} new images.")
print(f"Your updated dataset is in: {output_dir}")