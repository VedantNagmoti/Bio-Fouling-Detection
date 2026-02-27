# Marine Fouling Detection and Analysis

This project uses computer vision and machine learning to detect and analyze marine biofouling on ship hulls. It identifies different types of fouling, calculates the extent of coverage, and provides actionable insights like estimated fuel penalties and cleaning urgency scores through a web-based dashboard.

## Project Structure

-   `index.html`: A web dashboard to visualize the fouling analysis results from a JSON file.
-   `SAM.ipynb`: A Jupyter Notebook that uses the Segment Anything Model (SAM) and CLIP to perform instance segmentation and classification of fouling from images. It generates a `fouling_results.json` file.
-   `EfficientNet.ipynb`: A Jupyter Notebook for training an EfficientNet model to classify the severity of fouling (SLoF) on images.
-   `fouling_results.json`: Sample output from the analysis notebook, containing details about detected fouling patches.
-   `biofouling_dataset/`: Directory containing the image dataset for training the classification model.
    -   `metadata.csv`: Contains image paths and labels.
    -   `images/`: Contains the image files.
-   `dinov2_vitB14/`: Contains a pre-trained DINOv2 Vision Transformer model for feature extraction or classification.
-   `vessel1/`, `vessel2/`: Directories containing sample vessel images for analysis.
-   `*.csv`: Various CSV files for data analysis and model validation.

## How to Run

### 1. Analyze Vessel Images

1.  Open the `SAM.ipynb` notebook in a Jupyter environment.
2.  Modify the image paths in the notebook to point to the vessel images you want to analyze (e.g., in `vessel1/` or `vessel2/`).
3.  Run the notebook cells to perform segmentation and classification. This will generate a `fouling_results.json` file.

### 2. Visualize the Results

1.  Open the `index.html` file in a web browser.
2.  Click the "Choose File" button and select the `fouling_results.json` file generated in the previous step.
3.  The dashboard will load the data and display the analysis, including fouling coverage, severity, type distribution, fuel penalty estimate, and a cleaning recommendation.

### (Optional) Train the Classification Model

1.  Open the `EfficientNet.ipynb` notebook.
2.  Ensure the `biofouling_dataset/` is in the correct path.
3.  Run the notebook to train the EfficientNet model on the provided dataset.
