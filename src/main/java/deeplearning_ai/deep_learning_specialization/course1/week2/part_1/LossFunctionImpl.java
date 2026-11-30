package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

public class LossFunctionImpl implements LossFunction {

    private static LossFunction lossFunction;

    private Helper helper;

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

    private void fillHelper(
        LogisticRegression logisticRegression,
        Double[] aSampleFeatureVector,
        Double realTarget
    ) {
        Double z = logisticRegression.getLinerRegressionPart().apply(aSampleFeatureVector);
        Double yHat = logisticRegression.getSigmoidFunction().apply(z);

        double dL_dyHat  = lossFunction.dL_dPrediction(yHat, realTarget);
        double dyHat_dz = logisticRegression.getSigmoidFunction().calculateDerivative(z);

        this.helper = new Helper(dL_dyHat, dyHat_dz);
    }

    @Override
    public double[] getAll_dL_dwj(
        LogisticRegression logisticRegression,
        Double[] aSampleFeatureVector,
        Double realTarget
    ) {
        this.fillHelper(logisticRegression, aSampleFeatureVector, realTarget);

        int n = logisticRegression.getLinerRegressionPart().getWeights().length;
        double[] derivatives = new double[n];
        for (int j = 0; j < n; j++){
            double dz_dwj = logisticRegression.getLinerRegressionPart().dw_j(j, aSampleFeatureVector);
            double dL_dwj = this.helper.dL_dyHat * this.helper.dyHat_dz * dz_dwj;

            derivatives[j] = dL_dwj;
        }
        return derivatives;
    }

    @Override
    public double dL_db(
        LogisticRegression logisticRegression,
        Double[] aSampleFeatureVector,
        Double realTarget
    ) {
        this.fillHelper(logisticRegression, aSampleFeatureVector, realTarget);

        double dz_db = logisticRegression.getLinerRegressionPart().db(aSampleFeatureVector);
        double dL_db = this.helper.dL_dyHat * this.helper.dyHat_dz * dz_db;
        return dL_db;
    }

    private class Helper {
        public final double dL_dyHat;
        public final double dyHat_dz;

        public Helper(double dL_dyHat, double dyHat_dz) {
            this.dL_dyHat = dL_dyHat;
            this.dyHat_dz = dyHat_dz;
        }
    }
}
