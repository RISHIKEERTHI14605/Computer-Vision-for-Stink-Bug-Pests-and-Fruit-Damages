# Computer Vision for Stink Bug Pest and Fruit Damage Detection

## Introduction
This project focuses on using computer vision and deep learning techniques to detect stink bug pests and identify fruit damage caused by their infestation. Stink bugs are harmful agricultural pests that significantly reduce crop quality and yield. Early detection using automated image analysis can help farmers take timely preventive measures and reduce economic losses.

## Problem Statement
Traditional methods of pest detection rely on manual inspection, which is time-consuming, labor-intensive, and not feasible for large agricultural fields. Delayed detection of stink bugs often leads to severe fruit damage, increased pesticide usage, and reduced productivity. An automated and accurate detection system is therefore required.

## Proposed Solution
The proposed system uses image processing and convolutional neural networks (CNNs) to analyze images of crops and fruits. Object detection models such as YOLO or Faster R-CNN are trained to identify stink bugs and damaged fruit areas, including discoloration, puncture marks, and surface scars. The system provides fast and reliable detection, enabling early intervention.

## Technologies Used
- Python  
- OpenCV  
- TensorFlow / PyTorch  
- Deep Learning (CNNs)  
- YOLO / Faster R-CNN  
- NumPy and Matplotlib  

## Applications
- Smart agriculture systems  
- Automated crop monitoring  
- Pest detection using drones  
- Precision pesticide spraying  
- Decision support for farmers  

## Future Scope
The project can be extended to detect multiple pest species, integrate IoT sensors for environmental data, deploy real-time detection on drones or mobile devices, and build a web or mobile application for farmers and agricultural experts.

## program code
```
function err=testcnn(cnn, test_xx, test_yy)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

 cnn = ffcnn(cnn, test_xx);
 
 if cnn.layers{cnn.no_of_layers}.type ~= 'f'
  zz=[];
  for k=1:cnn.layers{cnn.no_of_layers}.no_featuremaps
                   ss =size(cnn.layers{cnn.no_of_layers}.featuremaps{k});
                   zz =[zz; reshape(cnn.layers{cnn.no_of_layers}.featuremaps{k}, ss(1)*ss(2), ss(3))];
  end
   cnn.layers{cnn.no_of_layers}.outputs = zz;
 end
 
[a, l1]=max(cnn.layers{cnn.no_of_layers}.outputs, [],1);
[b, l2]=max(test_yy, [], 1);
idx = find(l1 ~= l2);

err = length(idx)/prod(size(l1));

display 'test error is'
err

function cnn1=loadcnn(filename)
%calls load to load variables
cnn1.namaste=1;
load(filename, 'cnn1')

function [itrfin] = multisvm( T,C,test )
%Inputs: T=Training Matrix, C=Group, test=Testing matrix
%Outputs: itrfin=Resultant class

itrind=size(test,1);
itrfin=[];
Cb=C;
Tb=T;
for tempind=1:itrind
    tst=test(tempind,:);
    C=Cb;
    T=Tb;
    u=unique(C);
    N=length(u);
    c4=[];
    c3=[];
    j=1;
    k=1;
    if(N>2)
        itr=1;
        classes=0;
        cond=max(C)-min(C);
        while((classes~=1)&&(itr<=length(u))&& size(C,2)>1 && cond>0)
        %This while loop is the multiclass SVM Trick
            c1=(C==u(itr));
            newClass=c1;
            %svmStruct = svmtrain(T,newClass,'kernel_function','rbf'); % I am using rbf kernel function, you must change it also
            svmStruct = svmtrain(T,newClass);
            classes = svmclassify(svmStruct,tst);
        
            % This is the loop for Reduction of Training Set
            for i=1:size(newClass,2)
                if newClass(1,i)==0;
                    c3(k,:)=T(i,:);
                    k=k+1;
                end
            end
        T=c3;
        c3=[];
        k=1;
        
            % This is the loop for reduction of group
            for i=1:size(newClass,2)
                if newClass(1,i)==0;
                    c4(1,j)=C(1,i);
                    j=j+1;
                end
            end
        C=c4;
        c4=[];
        j=1;
        
        cond=max(C)-min(C); % Condition for avoiding group 
                            %to contain similar type of values 
                            %and the reduce them to process
        
            % This condition can select the particular value of iteration
            % base on classes
            if classes~=1
                itr=itr+1;
            end    
        end
    end

valt=Cb==u(itr);		% This logic is used to allow classification
val=Cb(valt==1);		% of multiple rows testing matrix
val=unique(val);
itrfin(tempind,:)=val;  
end

end

function savecnn(cnn, filename)
%%%% save cnn weights and biases in a file
cnn1.namaste = 1;
cnn1.no_of_layers = cnn.no_of_layers;
cnn1.input_image_height = cnn.input_image_height;
cnn1.input_image_width = cnn.input_image_width; 
cnn1.no_of_input_channels = cnn.no_of_input_channels;


cnn1.layers{1}.type = cnn.layers{1}.type;
cnn1.layers{1}.no_featuremaps = cnn.layers{1}.no_featuremaps;
cnn1.layers{1}.featuremap_width = cnn.layers{1}.featuremap_width;
cnn1.layers{1}.featuremap_height =cnn.layers{1}.featuremap_height ;
cnn1.layers{1}.prev_layer_no_featuremaps = cnn.layers{1}.prev_layer_no_featuremaps;

%default parameters
cnn1.loss_func=cnn.loss_func;
cnn1.regularization_const = cnn.regularization_const;
cnn1.learning_rate =cnn.learning_rate;

for i=2:cnn.no_of_layers
    cnn1.layers{i}.type = cnn.layers{i}.type;
    if cnn.layers{i}.type == 'c'
        kk=0;
        
        for j=1:cnn.layers{i}.no_featuremaps
            for k=1:cnn.layers{i-1}.no_featuremaps
                kk = kk+1;
                cnn1.layers{i}.K(:,:,kk)= cnn.layers{i}.K(:,:,kk);
            end
            cnn1.layers{i}.b(j)= cnn.layers{i}.b(j);
        end
        cnn1.layers{i}.act_func= cnn.layers{i}.act_func;
        cnn1.layers{i}.no_featuremaps = cnn.layers{i}.no_featuremaps;
        cnn1.layers{i}.kernel_width = cnn.layers{i}.kernel_width;
        cnn1.layers{i}.kernel_height = cnn.layers{i}.kernel_height;
        cnn1.layers{i}.featuremap_width = cnn.layers{i}.featuremap_width;
        cnn1.layers{i}.featuremap_height = cnn.layers{i}.featuremap_height;
        
    end
    
    if cnn.layers{i}.type == 'p'
        cnn1.layers{i}.subsample_rate = cnn.layers{i}.subsample_rate;
        cnn1.layers{i}.subsample_method = cnn.layers{i}.subsample_method;
        cnn1.layers{i}.no_featuremaps = cnn.layers{i}.no_featuremaps;
        cnn1.layers{i}.featuremap_width = cnn.layers{i}.featuremap_width;
        cnn1.layers{i}.featuremap_height = cnn.layers{i}.featuremap_height;
        cnn1.layers{i}.act_func = cnn.layers{i}.act_func;
        
    end
    
     if cnn.layers{i}.type == 'f'
         cnn1.layers{i}.no_of_nodes = cnn.layers{i}.no_of_nodes;
         cnn1.layers{i}.act_func = cnn.layers{i}.act_func;
         cnn1.layers{i}.no_of_inputs = cnn.layers{i}.no_of_inputs;
         cnn1.layers{i}.convert_input_to_1D = cnn.layers{i}.convert_input_to_1D;
         cnn1.layers{i}.W = cnn.layers{i}.W;
         cnn1.layers{i}.b = cnn.layers{i}.b ;
     end
    
    
end

save(filename, 'cnn1');

function cnn=traincnn(cnn,x,y, no_of_epochs,batch_size)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

m=1;
%only images either grayvalues or RGB
m_index=1;
if size(x,4) > 1 %RGB
    m=size(x,4);
    m_index=4; %example index
else
    m=size(x,3);
    m_index=3;
end
no_of_batches = m/batch_size; %should be integer
if rem(m, batch_size) ~=0
    error('no_of_batches should be integer');
end

if cnn.loss_func == 'auto'
   cnn.loss_func = 'quad'; %quadtratic
   if cnn.layers{cnn.no_of_layers}.act_func == 'sigm'
       cnn.loss_func = 'cros' ; %cross_entropy';
   elseif cnn.layers{cnn.no_of_layers}.act_func == 'tanh'
       cnn.loss_func = 'quad';
   
       
   end
elseif strcmp(cnn.loss_func, 'cros') == 1 & strcmp(cnn.layers{cnn.no_of_layers}.act_func, 'sigm') == 0
    display 'Not tested for gradient checking for cross entropy cost function other than sigm layer'
end

cnn.CalcLastLayerActDerivative =1;
if cnn.loss_func == 'cros' 
    if cnn.layers{cnn.no_of_layers}.act_func == 'soft'
        cnn.CalcLastLayerActDerivative =0;
    elseif cnn.layers{cnn.no_of_layers}.act_func == 'sigm'
        cnn.CalcLastLayerActDerivative =0;
    end    
end

if cnn.layers{cnn.no_of_layers}.act_func == 'none'
    cnn.CalcLastLayerActDerivative =0;
end

display 'training started...'
cnn.loss_array=[];
for i=1:no_of_epochs
    tic
    for j=1:batch_size:m
        if m_index==4
            xx = x(:,:,:,j:j+batch_size-1);
        else
            xx = x(:,:,j:j+batch_size-1);
        end
        yy =y(:,j:j+batch_size-1);
        cnn=ffcnn(cnn, xx);
        cnn = bpcnn(cnn,yy);
        cnn =gradientdescentcnn(cnn);
        
        cnn.loss_array = [cnn.loss_array cnn.loss];
    end
    toc
end
plot(1:no_of_epochs*no_of_batches, cnn.loss_array)

```
## Output
<img width="1600" height="900" alt="image" src="https://github.com/user-attachments/assets/57750f89-f81a-4b6c-9efa-415325e6da73" />
<img width="1600" height="900" alt="image" src="https://github.com/user-attachments/assets/bd533509-badf-468d-856b-88f3a1415576" />
<img width="1600" height="900" alt="image" src="https://github.com/user-attachments/assets/06fcc509-a030-4203-9fc9-4325b4180c97" />
<img width="1600" height="900" alt="image" src="https://github.com/user-attachments/assets/26ec0519-451d-44c4-bf93-c8dc36b4e8a7" />


## Conclusion
This project demonstrates how computer vision and deep learning can be effectively applied in agriculture to detect pests and fruit damage. The system improves monitoring efficiency, reduces crop loss, and supports sustainable farming practices.

## License
This project is licensed under the MIT License.
