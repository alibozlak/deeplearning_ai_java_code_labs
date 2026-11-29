package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

import deeplearning_ai.machine_learning_specialization.course1.week2.loop_programming.MultivariableFunction;

public interface LogisticRegression extends MultivariableFunction {

    MultivariableFunction getLinerRegressionPart();    
    SigmoidFunction getSigmoidFunction();
}
