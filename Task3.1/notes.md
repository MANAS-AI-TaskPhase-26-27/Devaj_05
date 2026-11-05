cv2.imread(<imagedirectory>, <waytoberead>) reads the image file from the program’s current working directory and returns it as image data. The code stores that data in img. If the file can’t be found or read, img is usually None. the second paramter if 1 loads color image, 0 greyscale image, -1 orignal image including alpha channel

cv2.imshow(<windowname>,<theimagefile> ) opens a window titled Image and displays the image .
cv2.waitKey(0) waits until you press a key. The 0 means it waits indefinitely; a positive number would wait that many milliseconds.
cv2.destroyAllWindows() closes the OpenCV windows.
cv2.imwrite(<Newname>, <whichimagetyocopy>) creates a new iomage file in the pwd with a new name.
* if we print the image we get a 2d array of the pixels in that image