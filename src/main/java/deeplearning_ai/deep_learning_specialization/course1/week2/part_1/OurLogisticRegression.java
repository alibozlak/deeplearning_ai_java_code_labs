package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

import deeplearning_ai.machine_learning_specialization.course1.week2.loop_programming.MultivariableFunction;
import deeplearning_ai.machine_learning_specialization.course1.week2.loop_programming.OurModel;

public class OurLogisticRegression implements LogisticRegression {

    private MultivariableFunction linearRegressionPart;
    private final SigmoidFunction sigmoidFunction;
    
    private static LogisticRegression logisticRegression;

    private OurLogisticRegression(MultivariableFunction initialLinearRegressionPart) {
        this.linearRegressionPart = initialLinearRegressionPart;
        this.sigmoidFunction = SigmoidFunctionImpl.create();
    }

    public static LogisticRegression create(MultivariableFunction initialLinearRegressionPart){
        if (logisticRegression == null)
            logisticRegression = new OurLogisticRegression(initialLinearRegressionPart);
        return logisticRegression;
    }

    public static LogisticRegression create(Double[] initialWeights, Double initialBias) {
        if (logisticRegression == null){
            MultivariableFunction initialLinearPart = OurModel.createModel(initialWeights, initialBias);
            logisticRegression = new OurLogisticRegression(initialLinearPart);
        }
        return logisticRegression;
    }

    @Override
    public MultivariableFunction getLinerRegressionPart() {
        return this.linearRegressionPart;
    }

    @Override
    public Double[] getWeights() {
        return this.linearRegressionPart.getWeights();
    }

    @Override
    public Double getBias() {
        return this.linearRegressionPart.getBias();
    }

    @Override
    public void updateWeights(Double[] newWeights) {
        this.linearRegressionPart.updateWeights(newWeights);
    }

    @Override
    public void updateBias(Double newBias) {
        this.linearRegressionPart.updateBias(newBias);
    }

    /**  
     * Method applies <b>Chain Rule</b>. Because model is sigmoid(linearPart). 
     */
    @Override
    public double dw_j(int jThFeature, Double[] sampleFeatureVector) {
        double dz_dwj = this.linearRegressionPart.dw_j(jThFeature, sampleFeatureVector);

        Double z = this.getZ(sampleFeatureVector);
        double dSigmoid_dz = this.sigmoidFunction.calculateDerivative(z);
        
        return dSigmoid_dz*dz_dwj;
    }

    private Double getZ(Double[] sampleFeatureVector) {
        return this.linearRegressionPart.apply(sampleFeatureVector);
    }

    @Override
    public Double apply(Double[] aSampleFeatureVector) {
        Double z = this.getZ(aSampleFeatureVector);
        return this.sigmoidFunction.apply(z);
    }

    @Override
    public SigmoidFunction getSigmoidFunction() {
        return this.sigmoidFunction;
    }

    @Override
    public double db(Double[] sampleFeatureVector) {
        double dz_db = this.linearRegressionPart.db(sampleFeatureVector);

        Double z = this.getZ(sampleFeatureVector);
        double dSigmoid_dz = this.sigmoidFunction.calculateDerivative(z);

        return dSigmoid_dz*dz_db;
    }
}
