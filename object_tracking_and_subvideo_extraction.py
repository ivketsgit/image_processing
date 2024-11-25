import cv2
import numpy as np
from read_video import *
from math import sqrt

def Median_Background_Estimation(cap):
    # Randomly select 25 frames
    frameIds = cap.get(cv2.CAP_PROP_FRAME_COUNT) * np.random.uniform(size=15)
    
    # Store selected frames in an array
    frames = []
    for fid in frameIds:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        frames.append(frame)
    
    # Calculate the median along the time axis
    medianFrame = np.median(frames, axis=0).astype(dtype=np.uint8)  
    
    return medianFrame

def is_point_in_square(dot_center, corners):
    return corners[0] <= dot_center[0] <= corners[2] and corners[1] <= dot_center[1] <= corners[3]


class ListManager:
    def __init__(self):
        """
        Initialize the class with an empty list of lists.
        """
        self.list_of_lists = []

    def find_sublist_with_element(self, element):
        """
        Check if an element is in any sublist.
        Return the sublist if found, otherwise None.
        """
        for sublist in self.list_of_lists:
            if element in sublist:
                return sublist
        return None

    def add_to_sublist(self, element, sublist):
        """
        Add an element to the specified sublist if it's not already present.
        """
        if sublist in self.list_of_lists:
            if element not in sublist:
                self.list_of_lists.remove(sublist)
                sublist.append(element)
                self.list_of_lists.append(sublist)
        return sublist

    def combine_sublists(self, sublist1, sublist2):
        """
        Combine two sublists, adding only elements not already in the first sublist.
        """
        if sublist1 in self.list_of_lists and sublist2 in self.list_of_lists:
            for element in sublist2:
                if element not in sublist1:
                    sublist1.append(element)
            self.list_of_lists.remove(sublist2)
        return sublist1

    def add_new_sublist(self, sublist):
        """
        Add a new sublist to the list of lists.
        """
        self.list_of_lists.append(sublist)

    def __str__(self):
        """
        Return the string representation of the list of lists.
        """
        return str(self.list_of_lists)

def Frame_differencing(preprocessing=True):
    cap = cv2.VideoCapture('videos/vtest.avi')
    medianFrame = Median_Background_Estimation(cap)
    grayMedianFrame = cv2.cvtColor(medianFrame, cv2.COLOR_BGR2GRAY)

    # Loop over all frames
    ret = True
    iterator = 0
    track_object = [[],[],[],[],[]] # TODO change if change iter_over_amount
    iter_over_amount = 5
    while(ret):
        if iterator % iter_over_amount == 0:                    
            linked_with = ListManager()
            for i in range(iter_over_amount): #iterate over 5 frames
                objects_in_frame = track_object[i]
                for k in range(len(objects_in_frame)): #iterate over the object in the frame
                    object = objects_in_frame[k]

                    for j in range(i+1,iter_over_amount): #iterate over the frames that are left
                        objects_in_other_frame = track_object[j]
                        for l in range(len(objects_in_other_frame)): #iterate over the object in the other frame
                            other_object = objects_in_other_frame[l]

                            if is_point_in_square(object[4], other_object[5]) or is_point_in_square(other_object[4], object[5]): #if object 1 overlaps the middelpoint of object 2 or object 2 overlaps the middelpoint of object 1
                                object_1 = linked_with.find_sublist_with_element([i,k]) #Check wheter object is already seen
                                object_2 = linked_with.find_sublist_with_element([j,l]) #Check wheter object is already seen
                                if object_1 == object_2 and object_1 is not None and object_2 is not None: # object are already related
                                    pass
                                elif object_1 is not None and object_2 is not None: # object are not related and should be
                                    linked_with.combine_sublists(object_1, object_2)
                                elif object_1 is None and object_2 is not None: #object object 1 should be related to object 2
                                    linked_with.add_to_sublist([i,k], object_2)
                                elif object_1 is not None and object_2 is None: #object object 2 should be related to object 1
                                    linked_with.add_to_sublist([j,l], object_1)
                                elif object_1 is None and object_2 is None: #objects are new to the list of lists and should form own list
                                    linked_with.add_new_sublist([[i,k],[j,l]])
                                              
            for i, list in enumerate(linked_with.list_of_lists): # iterate over list of lists, every sublist contains items with are related
                corners = [10**10, 10**10, 0, 0] # x, y, x + w, y + h
                for object in list: 
                    #allocate a np array of correct size
                    c = corners
                    frame = object[0]
                    item = object[1]
                    corners_obj = 5

                    object_data_corner = track_object[frame][item][corners_obj]
                    corners[0] = min(c[0], object_data_corner[0])
                    corners[1] = min(c[1], object_data_corner[1])
                    corners[2] = max(c[2], object_data_corner[2])
                    corners[3] = max(c[3], object_data_corner[3])

                size_x = corners[2] - corners[0]
                size_y = corners[3] - corners[1]
                coulors = 3
                array = np.zeros((iter_over_amount,size_y, size_x,coulors), dtype=np.uint8)

                offset_x = corners[0]
                offset_y = corners[1]

                for object in list: #add objects to the 4D array
                    frame = object[0]
                    item = object[1]
                    object_data = track_object[frame][item]
                    x, y, w, h = object_data[0], object_data[1], object_data[2], object_data[3]
                    array[frame, y - offset_y : y+h - offset_y, x - offset_x : x+w - offset_x] = object_data[6]
                
                cv2.imshow('frame 0 ' + str(i), array[0])
                cv2.imshow('frame 1 ' + str(i), array[1])
                cv2.imshow('frame 2 ' + str(i), array[2])
                cv2.imshow('frame 3 ' + str(i), array[3])
                cv2.imshow('frame 4 ' + str(i), array[4])
                
                cv2.moveWindow('frame 0 ' + str(i), 250*i, 0)
                cv2.moveWindow('frame 1 ' + str(i), 250*i, 150)
                cv2.moveWindow('frame 2 ' + str(i), 250*i, 300)
                cv2.moveWindow('frame 3 ' + str(i), 250*i, 450)
                cv2.moveWindow('frame 4 ' + str(i), 250*i, 600) 

            cv2.waitKey(0)
            for i, _ in enumerate(linked_with.list_of_lists):
                cv2.destroyWindow('frame 0 ' + str(i))
                cv2.destroyWindow('frame 1 ' + str(i))
                cv2.destroyWindow('frame 2 ' + str(i))
                cv2.destroyWindow('frame 3 ' + str(i))
                cv2.destroyWindow('frame 4 ' + str(i))

            track_object = [[],[],[],[],[]]
        
        # Read frame
        ret, frame_og = cap.read()
        # Convert current frame to grayscale
        frame = cv2.cvtColor(frame_og, cv2.COLOR_BGR2GRAY)
        # Calculate absolute difference of current frame and  the median frame
        if preprocessing:
            frame_gaus = cv2.GaussianBlur(frame, ksize=(5, 5), sigmaX=0.0) 
            dframe = cv2.absdiff(frame_gaus, grayMedianFrame)
        else:
            dframe = cv2.absdiff(frame, grayMedianFrame)
        
        #remove the shadows change second arg depending on lightlevel
        th, dframe = cv2.threshold(dframe, 50, 255, cv2.THRESH_BINARY) 
        #remove small contours
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dframe = cv2.morphologyEx(dframe, cv2.MORPH_OPEN, kernel)

        #draws countours around moving patches
        contours, hierarchy = cv2.findContours(image=dframe, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_NONE)
        mask = np.zeros_like(frame)
        cv2.drawContours(mask, contours, contourIdx=-1, color=255, thickness=cv2.FILLED)

        #merge close masks
        kernel_dilate = np.ones((15, 15), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel_dilate)
        kernel_erode = np.ones((12, 12), np.uint8)
        mask_reduced = cv2.erode(mask_dilated, kernel_erode)

        #create contours around merged masks
        contours, hierarchy = cv2.findContours(image=mask_reduced, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_NONE)
        min_contour_area = 50  # Define your minimum area threshold
        large_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_contour_area]
        mask_2 = np.zeros_like(frame)
        cv2.drawContours(mask_2, large_contours, contourIdx=-1, color=255, thickness=cv2.FILLED)
        
        #draw squars around countours 
        frame_out = frame_og.copy()
        frame_out_2 = cv2.bitwise_and(frame_out, frame_out, mask=mask_2)
        frame_out_3 = frame_og.copy()
        frame_out_4 = cv2.bitwise_and(frame_out_3, frame_out_3, mask=mask_2)
        for cnt in large_contours:
            x, y, w, h = cv2.boundingRect(cnt)
            dot_center = (x+w//2, y+h//2)  # Position of the dot (x, y)
            dot_color = (0,0,255)  # Green color (B, G, R)
            dot_radius = 1           # Radius of the dot
            thickness = -1           # Solid fill
            cv2.circle(frame_out_2, dot_center, dot_radius, dot_color, thickness)
            frame_out = cv2.rectangle(frame_out_2, (x, y), (x+w, y+h), (0, 0, 200), 3)
            corners = (x,y,x+w,y+h)
            track_object[iterator % 5].append([x, y, w, h, dot_center, corners, frame_out_4[y:y+h, x:x+w]])

        cv2.imshow('frame_out_2', frame_out_2)

        # Display results
        """
        # Apply edge detection (e.g., Canny) only within the contours
        edges = cv2.Canny(frame, 50, 150)
        cv2.imshow('edges pre', edges)
        edges = cv2.bitwise_and(edges, mask_reduced)  # Mask the edge
        cv2.imshow('edges', edges)
        """
        cv2.imshow('frame_og', frame_og)
        cv2.waitKey(0)
        iterator += 1
        
    # Release video object
    cap.release()
    
    # Destroy all windows
    cv2.destroyAllWindows()


def main():
    Frame_differencing()

main()
