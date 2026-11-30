package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

public interface CostFunction {
    
    /**
     * Method calculates cost <b>With Loop</b>. <br>
     * 
     * @param featureMatrix m x n matrix. n = feature_size, m = data_count
     * @param targets a IR^m vector (row matrix)
     * @param logisticRegression 
     * @return logisticRegression's cost.
     */
    double calculateCost(Double[][] featureMatrix, Double[] targets, LogisticRegression logisticRegression);
}
