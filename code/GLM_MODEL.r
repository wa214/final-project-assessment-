#Machine Learning Final Project
#Student:wa214
#R_LIBS_USER=~/R/library Rscript code/GLM_MODEL
#1. Load libraries
library(nnet)
library(caret)

# Load the dataset (Telco Churn)
data<-read.csv("data/ObesityDataSet_raw_and_data_sinthetic.csv", header = TRUE)

# The target must be a factor for classsification
data[["NObeyesdad"]] <-as.factor(data[["NObeyesdad"]])

# Train/Test Split 70:30
set.seed(123)
train_index <- createDataPartition(data$NObeyesdad, p =0.7, list = FALSE)
train_data<-data[train_index, ]
test_data <- data[-train_index, ]
#Fit the GLM (Multinomial Logistic Regression)
cat("FITTING GLM..\n")
GLM_Model <- multinom(NObeyesdad~., data = train_data, trace =FALSE)

#Prediction test
cat("Making predictions...\n")
glm_predictions <- predict(GLM_Model, newdata =test_data)

#Evaluate the glm_model
cat("\n=============================================================\n")
cat("GLM Confusion Matrix & Accuracy\n")
cat("\n=============================================================\n")

Confusion_Matrix_GLM <- confusionMatrix(glm_predictions, test_data$NObeyesdad)
print(Confusion_Matrix_GLM)

cat("\nFinal GLM Accuracy:", round( Confusion_Matrix_GLM$overall["Accuracy"]*100,2), "%\n")