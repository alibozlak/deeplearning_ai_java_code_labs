package deeplearning_ai.deep_learning_specialization.course1.week2.part_2_vectorization;

import org.nd4j.linalg.api.ndarray.INDArray;

public class CostFunctionImpl implements CostFunction {

    private static CostFunction costFunction;

    private CostFunctionImpl(){}

    public static CostFunction create(){
        if (costFunction == null)
            costFunction = new CostFunctionImpl();
        return costFunction;
    }

    @Override
    public INDArray dL_dz(LogisticRegression logisticRegression, INDArray datasetFeatureMatrix, INDArray targets) {
        INDArray yHatVector = logisticRegression.applyAll(datasetFeatureMatrix);
        return yHatVector.sub(targets);
    }
}
