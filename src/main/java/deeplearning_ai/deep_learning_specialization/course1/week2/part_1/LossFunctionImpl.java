package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

public class LossFunctionImpl implements LossFunction {

    private static LossFunction lossFunction;

    private LossFunctionImpl(){}

    public static LossFunction create(){
        if (lossFunction == null)
            lossFunction = new LossFunctionImpl();
        return lossFunction;
    }

    @Override
    public double calculateLoss(
        Double[] aSampleFeatureVector, 
        Double realTarget,
        LogisticRegression logisticRegression
    ) {
        Double prediction = logisticRegression.apply(aSampleFeatureVector);
        return -realTarget*Math.log(prediction) - (1-realTarget)*Math.log(1-prediction);
    }

    @Override
    public double dL_dPrediction(Double prediction, Double realTarget) {
        return (1-realTarget)/(1-prediction) - realTarget/prediction;
    }
}
