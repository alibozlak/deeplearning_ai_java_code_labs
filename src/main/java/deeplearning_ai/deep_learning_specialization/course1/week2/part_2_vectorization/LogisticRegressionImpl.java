package deeplearning_ai.deep_learning_specialization.course1.week2.part_2_vectorization;

import org.nd4j.linalg.api.ndarray.INDArray;

import deeplearning_ai.machine_learning_specialization.course1.week2.with_nd4j.MultivariableFunction;
import deeplearning_ai.machine_learning_specialization.course1.week2.with_nd4j.OurModel;

public class LogisticRegressionImpl implements LogisticRegression {

    private MultivariableFunction linearRegressionPart;
    private final SigmoidFunction sigmoidFunction;

    private static LogisticRegression logisticRegression;

    private LogisticRegressionImpl(MultivariableFunction initialLinearRegression){
        this.linearRegressionPart = initialLinearRegression;
        this.sigmoidFunction = SigmoidFunctionImpl.create();
    }

    public static LogisticRegression create(MultivariableFunction initialLinearRegression){
        if (logisticRegression == null)
            logisticRegression = new LogisticRegressionImpl(initialLinearRegression);
        return logisticRegression;
    }

    public static LogisticRegression create(INDArray initialWeights, double initialBias){
        if (logisticRegression == null){
            MultivariableFunction initialLinearRegression = OurModel.create(initialWeights, initialBias);
            logisticRegression = new LogisticRegressionImpl(initialLinearRegression);
        }
        return logisticRegression;
    }

    @Override
    public INDArray getWeights() {
        return this.linearRegressionPart.getWeights();
    }

    @Override
    public double getBias() {
        return this.linearRegressionPart.getBias();
    }

    @Override
    public void updateWeights(INDArray newWeights) {
        this.linearRegressionPart.updateWeights(newWeights);
    }

    @Override
    public void updateBias(double newBias) {
        this.linearRegressionPart.updateBias(newBias);
    }

    @Override
    public INDArray applyAll(INDArray datasetFeatureMatrix) {
        INDArray zVector = this.linearRegressionPart.applyAll(datasetFeatureMatrix);
        INDArray yHatVector = this.sigmoidFunction.apply(zVector);

        return yHatVector;
    }

    @Override
    public Double apply(INDArray oneSampleFeatureVector) {
        Double z = this.linearRegressionPart.apply(oneSampleFeatureVector);
        Double yHat = 1 / (1 + Math.exp(-z));

        return yHat;
    }

    @Override
    public MultivariableFunction getLinearRegressionPart() {
        return this.linearRegressionPart;
    }

    @Override
    public SigmoidFunction getSigmoidFunction() {
        return this.sigmoidFunction;
    }
}
