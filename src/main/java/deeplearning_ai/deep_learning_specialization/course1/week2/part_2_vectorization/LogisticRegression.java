package deeplearning_ai.deep_learning_specialization.course1.week2.part_2_vectorization;

import deeplearning_ai.machine_learning_specialization.course1.week2.with_nd4j.MultivariableFunction;

public interface LogisticRegression extends MultivariableFunction {

    MultivariableFunction getLinearRegressionPart();
    SigmoidFunction getSigmoidFunction();
}
