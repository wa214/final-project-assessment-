#Machine Learning Final Project
#Student:wa214

#1. Load libraries
library(dplyr)
library(ggplot2)
library(nnet)

#2. Load the dataset (Telco Churn)
data<-read.csv("data/ObesityDataSet_raw_and_data_sinthetic.csv", header = TRUE)

#3. DATASET EXPOSITION
print("DATASET DIMENSIONS (Rows, Columns):")
print(dim(data))

print("First 5 Rows")
head(data)

print("Target Variable Distribution:")
table(data$NObeyesdad)

print("Missing Values:")
colSums(is.na(data))
#4. Model 1: Multinomial logistics Regression (GLM)
# We need to make sure the target variables is a factor (categorical)
data[["NObeyesdad"]]<- as.factor(data[["NObeyesdad"]])

#Fit the model using the 'nnet' package (which we installed)
#(We use a few key predictors here for speed)
glm_model<- multinom(NObeyesdad ~ Age + Height + Weight + FAF + TUE, data = data)

print("GLM Model Summary:")
summary(glm_model)

