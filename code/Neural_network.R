#Machine Learning Final Project
#Student:wa214
#R_LIBS_USER=~/R/library Rscript code/Neural_network.R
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

# Converting categorical variables to dummy variables
dummies <- dummyVars(NObeyesdad ~ ., data = train_data)
train_matrix <-predict(dummies, newdata = train_data)
test_matrix <-predict(dummies, newdata = test_data)

train_data_dummy <- as.data.frame(train_matrix)
train_data_dummy$NObeyesdad <- as.factor(train_data$NObeyesdad)

test_data_dummy <- as.data.frame(test_matrix)
test_data_dummy$NObeyesdad <- as.factor(test_data$NObeyesdad)

#Fitting the neural Network Model

cat("Fitting Neural Network...\n")
set.seed(123)

Neural_Network_model <- nnet( x = train_matrix, y = class.ind(train_data$NObeyesdad),size = 8,maxit =200, trace = FALSE)

#Predict and Evaluate

cat("Making predictions...\n")
Neural_network_raw_predictions <- predict(Neural_Network_model, newdata = test_matrix)

#Convert probabilities to class labels
Neural_network_predictions <- colnames(Neural_network_raw_predictions)[apply(Neural_network_raw_predictions, 1, which.max)]
Neural_network_predictions <- as.factor(Neural_network_predictions)

#Create confusion matrix
Confusion_Matrix_Neural_Network <- confusionMatrix(Neural_network_predictions, test_data$NObeyesdad)

cat("\n==================================\n")
cat("Neural Network Confusion Matrix & Accuracy\n")
cat("\n==================================\n")
print(Confusion_Matrix_Neural_Network)

cat("\nFinal Neural Network Accuracy:", round(Confusion_Matrix_Neural_Network$overall["Accuracy"] * 100, 2), "%\n")
