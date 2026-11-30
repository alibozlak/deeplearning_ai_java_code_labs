package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

public interface LossFunction {

    double calculateLoss(Double[] aSampleFeatureVector, Double realTarget, LogisticRegression logisticRegression);
    
    /** 
     * @param prediction LogisticRegression.apply(aSampleFeatureVector)
     * @param realTarget The sample's real target. 0 or 1.
     * @return dL/d_yHat = dL/dPrediction
     */
    double dL_dPrediction(Double prediction, Double realTarget);

    /**
     * Method applies <b>Chain Rule</b>.
     * 
     * @return All dL/dwj
     */
    double[] getAll_dL_dwj(
        LogisticRegression logisticRegression,
        Double[] aSampleFeatureVector,
        Double realTarget
    );

    double dL_db(
        LogisticRegression logisticRegression,
        Double[] aSampleFeatureVector,
        Double realTarget
    );
}
