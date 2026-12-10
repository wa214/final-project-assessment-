#Machine Learning Final Project
#Student:wa214
#R_LIBS_USER=~/R/library Rscript code/analysis.R
#1. Load libraries
library(dplyr)
library(ggplot2)
library(nnet)
library(caret)
library(randomForest)
library(e1071)

# Load the dataset (Telco Churn)
data<-read.csv("data/ObesityDataSet_raw_and_data_sinthetic.csv", header = TRUE)

# The target must be a factor for classsification
data[["NObeyesdad"]] <-as.factor(data[["NObeyesdad"]])

# Train/Test Split 70:30
set.seed(123)
train_index <- createDataPartition(data$NObeyesdad, p =0.7, list = FALSE)
train_data<-data[train_index, ]
test_data <- data[-train_index, ]

cat("Training set size:", nrow(train_data), "\n")
cat("Testing set size:", nrow(test_data), "\n\n")

#Fit the random forest model
cat("Fitting Random Forest ... (This takes about 10-20 seconds)\n")
set.seed(123)

# Note: NObeyesdad ~.' means use all columns as predictors
Random_forest_model <- randomForest(NObeyesdad ~., data= train_data, ntree = 500, importance = TRUE)
# Show Feature Importance (Needed for report)
cat("\n======================================\n")
cat("FEATURE IMPORTANCE (Which variables matter most?)\n")
cat("\n======================================\n")
#This ranks the variables by how much they reduce prediction error
importance_scores <- importance(Random_forest_model)
print(importance_scores[order(importance_scores[, "MeanDecreaseGini"], decreasing = TRUE),])

# Make prediction on the Tes set
cat("\nMaking predictions on test data...\n")
Random_forest_predictions <- predict (Random_forest_model, newdata =test_data)

#Evaluate the model
cat("\n======================================\n")
cat("CONFUSION MATRIX & ACCURACY")
cat("\n======================================\n")
Confusion_Matrix_random_forest <- confusionMatrix(Random_forest_predictions, test_data$NObeyesdad)
print(Confusion_Matrix_random_forest)

cat("\n FINAL RANDOM FOREST ACCURACY:", round(Confusion_Matrix_random_forest$overall["Accuracy"]*100,2),"%\n")

# Graphing results:
#1st graph (standard importance plot)
png("report/Importance level.png", width= 900, height = 600)
varImpPlot(Random_forest_model, main = "predictors importance", pch =19, col = "black")
dev.off()

#2nd graph (error rate)
png("Importance level lollipop.png", width= 900, height = 600)
plot(Random_forest_model, main = "Error rate vs Number of trees")
legend("topright", colnames(Random_forest_model$err.rate), col=1:8, cex=0.8, fill=1:8)
dev.off()

# 3rd graph (ggplot lollipop chart)

importance_scoresV2 <-  as.data.frame(importance(Random_forest_model))
importance_scoresV2$Variable <- rownames(importance_scoresV2)
importance_scoresV2 <- importance_scoresV2[order(importance_scoresV2$MeanDecreaseGini, decreasing = FALSE),]

importance_plot <-ggplot(importance_scoresV2, aes(x = MeanDecreaseGini, y =reorder(Variable, MeanDecreaseGini)))+
geom_point(color= "purple", size =4) +
geom_segment(aes(x=0, xend = MeanDecreaseGini, y = Variable, yend = Variable), color = "black") +
labs(title ="Random Forest Variable Importance", x = "Importance (MEan Decrease Gini)", y = NULL) +
theme_minimal() +
theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 16))

#saving graphs
ggsave("report/Importance_ranking.png", plot = importance_plot, width =8, height = 6, dpi =300)

cat("All graphs successfull saved to the 'report' folder!\n")