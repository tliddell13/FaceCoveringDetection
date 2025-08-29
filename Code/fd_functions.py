import cv2
import pandas as pd
import numpy as np
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from torchvision import transforms
from sklearn.svm import SVC
from skimage.feature import hog
from skimage import img_as_ubyte, io, color
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Functions to load the images and labels
# Create a dataset from the folder of images
def load_images(folder):
    images = []
    for filename in sorted(os.listdir(folder)):
        img = cv2.imread(os.path.join(folder,filename))
        if img is not None:
            images.append(img)
    return images

# Create a list of the labels
def labels_to_list(folder):
    labels = []
    for filename in sorted(os.listdir(folder)):
        # Read the txt file and append to the labels list
        with open(os.path.join(folder, filename), 'r') as file:
            label = file.read().strip()
            labels.append(label)
    return labels
    
# The CNN model
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, 5) #Convolutional layer with 3 input channels (RGB), 16 output channels, and a kernel size of 5x5
        self.pool = nn.MaxPool2d(2, 2) #Max pooling layer with a kernel size of 2 and stride of 2
        self.conv2 = nn.Conv2d(8, 16, 5) #Convolutional layer with 6 input channels, 16 output channels, and a kernel size of 5
        self.fc1 = nn.Linear(16 * 5 * 5, 100) #Fully connected layer with 16*5*5 input features and 120 output features
        self.fc2 = nn.Linear(100, 50) #Fully connected layer with 120 input features and 84 output features
        self.fc3 = nn.Linear(50, 3) # Fully connected layer with 84 input features and 3 output features

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) # First convolutional layer followed by a ReLU activation function and max pooling
        x = self.pool(F.relu(self.conv2(x))) # Second convolutional layer followed by a ReLU activation function and max pooling
        x = x.view(x.size(0), -1 ) # Flatten the output of the convolutional layers
        x = F.relu(self.fc1(x)) # First fully connected layer followed by a ReLU activation function
        x = F.relu(self.fc2(x)) # Second fully connected layer followed by a ReLU activation function
        x = self.fc3(x)
        return x

# The following functions for the sifter are adapted from INM3060 lab 6
# Write the above as a function so it can be used for all images
# This function will take a list of images and return the descriptors as a list
def extract_sift_features(X, default_descriptor_size=128):
    des_list = []
    for i in range(len(X)):
        img = img_as_ubyte(color.rgb2gray(X[i]))
        kp, des = cv2.SIFT_create().detectAndCompute(img, None)
        # Append list of descriptors if there are any
        if des is not None:
            des_list.append(des)
        else:
            # If there are no descriptors for an image fill it with a bunch of zeroes and print a message
            print(f"No descriptors found for image {i}. Using default descriptor.")
            default_descriptor = np.zeros((1, default_descriptor_size), dtype=np.float32)
            des_list.append(default_descriptor)
        
    return des_list

# Turn a list of descriptors into a histogram array
def descriptors_to_histograms(des_list, k, kmeans):
    hist_list = []
    idx_list = []
    # Take the descriptors and predict the cluster
    for des in des_list:
        hist = np.zeros(k)
        idx = kmeans.predict(des)
        idx_list.append(idx)
        # Count the number of descriptors in each cluster
        for j in idx:
            hist[j] = hist[j] + (1 / len(des))
        hist_list.append(hist)
        
    hist_array = np.vstack(hist_list)
    
    return hist_array, idx_list

# Helper function. Takes a list of images and a target size and returns a list of resized images
def resize_images(images, target_size):
    resized_images = []
    for image in images:
        resized_image = cv2.resize(image, target_size)
        resized_images.append(resized_image)
    return resized_images

# Helper function. Takes an image or images and returns the histogram array using the above functions
def sifter(X, kmeans):
    X = resize_images(X, (128, 128))
    des_list = extract_sift_features(X)
    # If the kmeans is not fit, then fit it (trainig). If it is fit, the this is testing mode
    # Only has cluster centers if it is fit
    if hasattr(kmeans, 'cluster_centers_') == False:
        kmeans.fit(np.vstack(des_list))
    hist_array, idx_list = descriptors_to_histograms(des_list, kmeans.n_clusters, kmeans)
    return hist_array, idx_list, kmeans

# If how the HOG features are extracted is changed, then the random forest model will need to be retrained
def get_hog_features(images, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1)):
    # Resize the images to the same size
    images = resize_images(images, (128, 128))

    HOG_features = []
    for image in images:
        features = hog(image, orientations=orientations, pixels_per_cell=pixels_per_cell, cells_per_block=cells_per_block, block_norm='L2-Hys', visualize=False, feature_vector=True, channel_axis=2)
        HOG_features.append(features)
    
    # Convert the HOG features to a dataframe
    HOG_features_df = pd.DataFrame(HOG_features)
    
    # Fill NaN values with 0
    HOG_features_df = HOG_features_df.fillna(0)
    
    return HOG_features_df.values.tolist()

# My MaskDetection implementation.
# SIFT and SVM will be called S_SVM, HOG and RF will be called HOG_RF and CNN will be called CNN
def MaskDetection(path, model, number=4):
    # Load the specified number of images, but pick randomly
    image_files = [f for f in os.listdir(path + 'images/')]
    label_files = [f for f in os.listdir(path + 'labels/')]
    # Randomly select the number of images specified
    selected_images = random.sample(image_files, number)
    images = []
    labels = []
    for image in selected_images:
        images.append(cv2.imread(path + 'images/' + image))
        # Get the corresponding label file name
        label_file = image.split('.')[0] + '.txt'
        # Check if the label file exists
        if label_file in label_files:
            # Read the label file
            label_path = path + 'labels/' + label_file
            with open(label_path, 'r') as f:
                label = f.read().strip()
            labels.append(label)
        else:
            labels.append(None)
    # Initialize the predictions with None of the same length as the images
    predictions = [None] * len(images)
    # Use the SIFT and SVM combo
    if model == 'S_SVM':
        # See if the models are loaded
        try:
            kmeans
            svm
        except NameError:
            kmeans = joblib.load('Models/kmeans.joblib')
            svm = joblib.load('Models/SVM.joblib')
        # Predict the labels
        # Get the histograms
        hist_array, idx_list, kmeans = sifter(images, kmeans)
        predictions = svm.predict(hist_array)
        print(predictions)
    # Use the HOG and RF combo
    elif model == 'HOG_RF':
        # Get the HOG features
        HOG_features = get_hog_features(images)
        # Load the pretrained RF model
        # See if the model is loaded
        try:
            rf
        except NameError:
            rf = joblib.load('Models/RF.joblib')
        # Predict the labels
        predictions = rf.predict(HOG_features)
        print(predictions)
    # Use the CNN model
    elif model == 'CNN':
        # See if the model is loaded
        try:
            cnn
        except NameError:
            # Not loaded, load with torch
            cnn = torch.load('Models/CNN.pth')
            cnn.eval()
        # Resize the images to the same size
        images = resize_images(images, (32, 32))
        # Convert the images to a tensor
        transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        transformed_images = [transform(image) for image in images]
        # Make predictions
        with torch.no_grad():
            predictions = cnn(torch.stack(transformed_images)).argmax(dim=1).numpy()
        print(predictions)

    # Dictionary for corresponding labels
    label_dict = {0: 'No mask', 1: 'Mask', 2: 'Incorrectly worn mask'}
    fig, ax = plt.subplots(1, 4, figsize=(25, 25))
    for i in range(len(images)):
        # Make them all the same size and color image
        resized_img = cv2.resize(images[i], (500, 500))  
        resized_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)
        ax[i].imshow(resized_img)
        ax[i].axis('off')
        # Set the title of each subplot to the corresponding label
        ax[i].set_title("Label: " + label_dict[int(labels[i])], fontsize=32)
        # Put the prediction on the bottom
        ax[i].text(0.5, -0.1, "Prediction: " + label_dict[int(predictions[i])], fontsize=32, ha='center', transform=ax[i].transAxes)

    plt.tight_layout() 
    plt.subplots_adjust(bottom=0.2) 
    plt.show()

# This function was adapted from the following source: https://www.analyticsvidhya.com/blog/2022/10/face-detection-using-haar-cascade-using-python/      
def MaskDetectionVideo(cascade_path, model_path, video_path):
    # Load the pre-trained face detection cascade classifier
    face_cascade = cv2.CascadeClassifier(cascade_path)
    # Load the model
    model = torch.load(model_path)
    model.eval()
    # Define the image transformations
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Open the video file
    video = cv2.VideoCapture(video_path)

    # Process the video frame by frame
    while True:
        # Read a frame from the video
        ret, frame = video.read()
        # If the frame is not read properly, break the loop
        if not ret:
            break

        # Detect faces in the frame
        faces = face_cascade.detectMultiScale(frame, scaleFactor=1.1, minNeighbors=4)

        # Process each detected face
        for (x, y, w, h) in faces:
            # Extract the face ROI from the frame
            face_roi = frame[y:y+h, x:x+w]

            # Preprocess the face ROI for mask detection
            face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            face_roi = cv2.resize(face_roi, (32, 32))
            face_roi = transform(face_roi)
            face_roi = face_roi.unsqueeze(0)

            # Make mask prediction
            with torch.no_grad():
                prediction = model(face_roi).argmax(dim=1).item()

            # Determine the label and color based on the prediction
            if prediction == 0:
                label = "No Mask"
                color = (0, 0, 255)  # Red
            elif prediction == 1:
                label = "Mask"
                color = (0, 255, 0)  # Green
            else:
                label = "Incorrect"
                color = (0, 255, 255)  # Yellow

            # Draw rectangle and label on the frame
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Display the frame with detected faces and mask labels
        cv2.imshow('Face Mask Detection', frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release the video capture and close the windows
    video.release()
    cv2.destroyAllWindows()
    


        