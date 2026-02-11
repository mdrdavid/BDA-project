# =====================================================
# BIG DATA ANALYTICS PROJECT IN R
# Uganda Martyrs University
# Academic Performance Prediction & Early Intervention
# =====================================================

# 1. Reproducibility
set.seed(123)

# =====================================================
# 2. DATA GENERATION (BIG DATA PERSPECTIVE)
# =====================================================

n <- 20000   # Large multi-semester dataset

student_data <- data.frame(
  StudentID = 1:n,
  
  # Electronic Attendance System
  Attendance = sample(40:100, n, replace = TRUE),
  
  # LMS Engagement Metrics
  LMS_Logins = rpois(n, lambda = 30),
  LMS_Assignments = sample(0:10, n, replace = TRUE),
  
  # Continuous Assessment (Coursework)
  Coursework = sample(30:100, n, replace = TRUE),
  
  # Computer-Based Examination Scores
  Exam = sample(30:100, n, replace = TRUE),
  
  # Behavioral & Demographic Factors
  StudyHours = round(runif(n, 1, 40), 1),
  Gender = sample(c("Male", "Female"), n, replace = TRUE),
  YearOfStudy = sample(1:4, n, replace = TRUE)
)

# Save dataset (simulating institutional data storage)
write.csv(student_data, "uganda_martyrs_big_data.csv", row.names = FALSE)

head(student_data)

# =====================================================
# 3. DATA LOADING & EXPLORATION
# =====================================================

library(data.table)
library(dplyr)
library(caret)
library(pROC)

student_data <- fread("uganda_martyrs_big_data.csv")

str(student_data)
summary(student_data)
colSums(is.na(student_data))

# =====================================================
# 4. FEATURE ENGINEERING (ACADEMIC LOGIC)
# =====================================================

student_data <- student_data %>%
  mutate(
    TotalScore = Coursework + Exam,
    AverageScore = round(TotalScore / 2, 1),
    
    # Academic Outcome
    Pass = ifelse(AverageScore >= 50, 1, 0),
    
    # Risk Category (Early Intervention Target)
    RiskLevel = case_when(
      AverageScore >= 70 ~ "Low Risk",
      AverageScore >= 50 ~ "Moderate Risk",
      TRUE ~ "High Risk"
    ),
    
    EngagementIndex = LMS_Logins + LMS_Assignments
  )

head(student_data)

# =====================================================
# 5. DESCRIPTIVE ANALYTICS
# =====================================================

# Overall pass rate
table(student_data$Pass)
prop.table(table(student_data$Pass))

# Risk distribution
table(student_data$RiskLevel)

# Pass rate by Gender
prop.table(table(student_data$Gender, student_data$Pass), 1)

# Pass rate by Year of Study
prop.table(table(student_data$YearOfStudy, student_data$Pass), 1)

# =====================================================
# 6. DIAGNOSTIC ANALYTICS
# =====================================================

# Correlation Matrix
cor_matrix <- cor(
  student_data[, .(Attendance, StudyHours, LMS_Logins,
                   LMS_Assignments, Coursework, Exam, TotalScore)]
)
cor_matrix

# Average performance by Risk Level
student_data %>%
  group_by(RiskLevel) %>%
  summarise(
    MeanAttendance = mean(Attendance),
    MeanEngagement = mean(EngagementIndex),
    MeanScore = mean(AverageScore)
  )

# =====================================================
# 7. VISUAL ANALYTICS
# =====================================================

# 1. Attendance vs Average Score
plot(
  student_data$Attendance,
  student_data$AverageScore,
  main = "Attendance vs Average Score",
  xlab = "Attendance (%)",
  ylab = "Average Score",
  pch = 16,
  col = rgb(0, 0, 1, 0.3)
)

# 2. LMS Engagement vs Average Score
plot(
  student_data$EngagementIndex,
  student_data$AverageScore,
  main = "LMS Engagement vs Performance",
  xlab = "Engagement Index",
  ylab = "Average Score",
  pch = 16,
  col = rgb(0, 0.6, 0, 0.3)
)

# 3. Histogram of Average Scores
hist(
  student_data$AverageScore,
  breaks = 30,
  col = "lightblue",
  main = "Distribution of Student Average Scores",
  xlab = "Average Score"
)

# 4. Boxplot by Gender
boxplot(
  AverageScore ~ Gender,
  data = student_data,
  col = c("orange", "lightgreen"),
  main = "Academic Performance by Gender",
  ylab = "Average Score"
)

# 5. Boxplot by Year of Study
boxplot(
  AverageScore ~ YearOfStudy,
  data = student_data,
  col = "lightgray",
  main = "Performance by Year of Study",
  xlab = "Year",
  ylab = "Average Score"
)

# 6. Barplot of Risk Levels
risk_counts <- table(student_data$RiskLevel)
barplot(
  risk_counts,
  col = c("red", "orange", "green"),
  main = "Student Academic Risk Distribution",
  ylab = "Number of Students"
)

# =====================================================
# 8. TRAIN-TEST SPLIT (SCALABLE ANALYTICS)
# =====================================================

train_index <- createDataPartition(student_data$Pass, p = 0.7, list = FALSE)
train_data <- student_data[train_index]
test_data <- student_data[-train_index]

# =====================================================
# 9. PREDICTIVE ANALYTICS (LOGISTIC REGRESSION)
# =====================================================

pass_model <- glm(
  Pass ~ Attendance + StudyHours + LMS_Logins +
    LMS_Assignments + Coursework + Exam,
  data = train_data,
  family = binomial
)

summary(pass_model)

# =====================================================
# 10. PREDICTIONS
# =====================================================

test_data$PredictedProb <- predict(pass_model, test_data, type = "response")

test_data$PredictedClass <- ifelse(test_data$PredictedProb >= 0.5, 1, 0)

# =====================================================
# 11. MODEL EVALUATION
# =====================================================

conf_matrix <- table(
  Actual = test_data$Pass,
  Predicted = test_data$PredictedClass
)

conf_matrix

accuracy <- mean(test_data$Pass == test_data$PredictedClass)
accuracy

# ROC Curve & AUC
roc_curve <- roc(test_data$Pass, test_data$PredictedProb)
plot(roc_curve, main = "ROC Curve - Academic Performance Model")
auc(roc_curve)

# =====================================================
# 12. EARLY INTERVENTION IDENTIFICATION
# =====================================================

# Students predicted as high risk (Fail probability > 0.6)
at_risk_students <- test_data %>%
  filter(PredictedProb < 0.4)

head(at_risk_students[, .(StudentID, PredictedProb, AverageScore)])


