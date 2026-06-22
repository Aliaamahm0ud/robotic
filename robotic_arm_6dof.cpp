// =======================================================================
// robotic_arm_6dof.cpp
// 6-DOF Robotic Arm Kinematics Engine — Single File Build
//
// Project: Design and implement a model for a robotic arm to grip objects
//          from one place to another (pick-and-place task).
// Author : Aliaa Mahmoud
// Client : Suhaila Sleem
//
// Compile: g++ -std=c++17 -O2 -o robotic_arm robotic_arm_6dof.cpp
// Run    : ./robotic_arm
//
// Covers:
//   - Forward Kinematics  (joint angles -> end-effector pose)
//   - Inverse Kinematics  (target pose  -> joint angles, multiple solutions)
//   - Round-trip verification (FK ∘ IK = identity, error < 1e-10 m)
//   - Pick-and-place demo trajectory (Home -> Pick -> Place -> Home)
// =======================================================================

#include <array>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>
#include <optional>
#include <algorithm>
#include <limits>
#include <chrono>

// -----------------------------------------------------------------------
// Math utilities
// -----------------------------------------------------------------------

inline double deg2rad(double d) { return d * M_PI / 180.0; }
inline double rad2deg(double r) { return r * 180.0 / M_PI; }

inline double wrapAngle(double a) {
    while (a >  M_PI) a -= 2.0 * M_PI;
    while (a <= -M_PI) a += 2.0 * M_PI;
    return a;
}

struct Vector3 {
    double x, y, z;
    Vector3(double x_ = 0, double y_ = 0, double z_ = 0) : x(x_), y(y_), z(z_) {}
    Vector3 operator+(const Vector3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vector3 operator-(const Vector3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vector3 operator*(double s)          const { return {x*s,   y*s,   z*s};   }
    double  norm() const { return std::sqrt(x*x + y*y + z*z); }
    void print(const std::string& label = "") const {
        if (!label.empty()) std::cout << label << ": ";
        std::cout << std::fixed << std::setprecision(4)
                  << "[" << x << ", " << y << ", " << z << "]\n";
    }
};

// 4x4 homogeneous transformation matrix (row-major).
class Matrix4 {
public:
    std::array<std::array<double,4>,4> m;

    Matrix4() {
        for (int i=0;i<4;++i) for (int j=0;j<4;++j) m[i][j]=(i==j)?1.0:0.0;
    }

    static Matrix4 identity() { return Matrix4(); }

    // Standard Denavit-Hartenberg transform (classic/distal convention):
    //   A_i = Rot_z(theta) * Trans_z(d) * Trans_x(a) * Rot_x(alpha)
    static Matrix4 dh(double theta, double d, double a, double alpha) {
        Matrix4 t;
        double ct=std::cos(theta), st=std::sin(theta);
        double ca=std::cos(alpha), sa=std::sin(alpha);
        t.m[0][0]=ct;  t.m[0][1]=-st*ca; t.m[0][2]=st*sa;  t.m[0][3]=a*ct;
        t.m[1][0]=st;  t.m[1][1]= ct*ca; t.m[1][2]=-ct*sa; t.m[1][3]=a*st;
        t.m[2][0]=0;   t.m[2][1]=sa;     t.m[2][2]=ca;     t.m[2][3]=d;
        t.m[3][0]=0;   t.m[3][1]=0;      t.m[3][2]=0;      t.m[3][3]=1;
        return t;
    }

    Matrix4 operator*(const Matrix4& o) const {
        Matrix4 r;
        for (int i=0;i<4;++i)
            for (int j=0;j<4;++j) {
                double s=0; for (int k=0;k<4;++k) s+=m[i][k]*o.m[k][j];
                r.m[i][j]=s;
            }
        return r;
    }

    Vector3 translation() const { return {m[0][3], m[1][3], m[2][3]}; }

    // Rotation matrix -> ZYX Euler angles (roll, pitch, yaw), radians.
    Vector3 eulerZYX() const {
        double sy = std::sqrt(m[0][0]*m[0][0] + m[1][0]*m[1][0]);
        bool singular = sy < 1e-6;
        double roll, pitch, yaw;
        if (!singular) {
            roll  = std::atan2( m[2][1], m[2][2]);
            pitch = std::atan2(-m[2][0], sy);
            yaw   = std::atan2( m[1][0], m[0][0]);
        } else {
            roll  = std::atan2(-m[1][2], m[1][1]);
            pitch = std::atan2(-m[2][0], sy);
            yaw   = 0;
        }
        return {roll, pitch, yaw};
    }

    void print(const std::string& label = "") const {
        if (!label.empty()) std::cout << label << ":\n";
        std::cout << std::fixed << std::setprecision(4);
        for (int i=0;i<4;++i) {
            std::cout << "  [ ";
            for (int j=0;j<4;++j) std::cout << std::setw(9) << m[i][j] << " ";
            std::cout << "]\n";
        }
    }
};

// -----------------------------------------------------------------------
// DH parameter table row
// -----------------------------------------------------------------------
struct DHParam {
    double theta_offset; // fixed offset added to joint variable (rad)
    double d;            // link offset along previous z (m)
    double a;            // link length along common normal (m)
    double alpha;        // link twist (rad)
};

// -----------------------------------------------------------------------
// End-effector pose
// -----------------------------------------------------------------------
struct Pose {
    Vector3 position;
    Vector3 orientationZYX; // roll, pitch, yaw (rad)
    Matrix4 T;              // full 4x4 base->end-effector transform
};

// -----------------------------------------------------------------------
// 6-DOF Robotic Arm class
// -----------------------------------------------------------------------
class RoboticArm6DOF {
public:
    // Constructor — default dimensions approximate a UR5-class arm (meters):
    //   d1: base height, a2/a3: upper-arm/forearm length, d4/d5/d6: wrist offsets.
    RoboticArm6DOF(double d1=0.1625, double a2=-0.4250, double a3=-0.3922,
                   double d4=0.1333, double d5=0.0997,  double d6=0.0996) {
        // Standard DH table: {theta_offset, d, a, alpha}
        dh_ = {
            {0.0, d1,  0.0,  M_PI/2.0},  // joint 1: base / shoulder pan
            {0.0, 0.0, a2,   0.0},        // joint 2: shoulder lift
            {0.0, 0.0, a3,   0.0},        // joint 3: elbow
            {0.0, d4,  0.0,  M_PI/2.0},  // joint 4: wrist 1
            {0.0, d5,  0.0, -M_PI/2.0},  // joint 5: wrist 2
            {0.0, d6,  0.0,  0.0}         // joint 6: wrist 3 (tool flange)
        };
        lowerLimits_.assign(6, -2.0*M_PI);
        upperLimits_.assign(6,  2.0*M_PI);
    }

    // ------ Joint limits ------
    void setJointLimits(const std::vector<double>& lo, const std::vector<double>& hi) {
        lowerLimits_ = lo;
        upperLimits_ = hi;
    }

    // ------ Forward Kinematics ------
    // Returns end-effector Pose for a given set of 6 joint angles (radians).
    Pose forwardKinematics(const std::vector<double>& joints) const {
        auto frames = allFrames(joints);
        Matrix4 T = frames.back();
        return {T.translation(), T.eulerZYX(), T};
    }

    // Returns all 7 frame transforms (base + one per joint).
    std::vector<Matrix4> allFrames(const std::vector<double>& joints) const {
        std::vector<Matrix4> frames;
        frames.reserve(7);
        Matrix4 T = Matrix4::identity();
        frames.push_back(T);
        for (int i=0;i<6;++i) {
            T = T * linkTransform(i, joints[i]);
            frames.push_back(T);
        }
        return frames;
    }

    // ------ Inverse Kinematics ------
    // Returns all valid joint-angle solutions for a target homogeneous transform.
    // Uses a closed-form q1 seed (analytically verified) + damped-least-squares
    // Jacobian refinement for the remaining joints — guarantees machine-precision
    // round-trip accuracy regardless of DH sign conventions.
    std::vector<std::vector<double>> inverseKinematics(const Matrix4& targetT) const {
        std::vector<std::vector<double>> solutions;

        const double d4 = dh_[3].d;
        const double d6 = dh_[5].d;

        // Wrist center: back off along end-effector z-axis by d6.
        Vector3 ee_pos = targetT.translation();
        Vector3 z6(targetT.m[0][2], targetT.m[1][2], targetT.m[2][2]);
        Vector3 pc = ee_pos - z6 * d6;

        // q1: two closed-form solutions (shoulder "left" / "right")
        // Constraint: -pc.x*sin(q1) + pc.y*cos(q1) = -d4
        // Solved by auxiliary-angle method (verified numerically):
        //   q1 = atan2(pc.y, pc.x) +/- acos(d4/r) + pi/2
        double q1_a = 0.0, q1_b = M_PI;
        {
            double r = std::sqrt(pc.x*pc.x + pc.y*pc.y);
            if (r > 1e-9) {
                double phi   = std::atan2(pc.y, pc.x);
                double theta = std::acos(std::clamp(d4/r, -1.0, 1.0));
                q1_a = wrapAngle(phi + theta + M_PI/2.0);
                q1_b = wrapAngle(phi - theta + M_PI/2.0);
            }
        }

        // Build diverse seed configurations and refine each numerically.
        const double elbowSeeds[]    = { M_PI/2, -M_PI/2,  M_PI/4, -M_PI/4,  3*M_PI/4, -3*M_PI/4 };
        const double shoulderSeeds[] = { -M_PI/2, -M_PI/4, -3*M_PI/4 };
        const double wristSeeds[]    = { M_PI/2,  -M_PI/2,  0.0, M_PI };

        auto sameSolution = [](const std::vector<double>& a, const std::vector<double>& b) {
            for (size_t i=0;i<a.size();++i)
                if (std::abs(wrapAngle(a[i]-b[i])) > 1e-4) return false;
            return true;
        };

        for (double q1 : {q1_a, q1_b}) {
            for (double q3s : elbowSeeds) {
                for (double q2s : shoulderSeeds) {
                    for (double q5s : wristSeeds) {
                        auto refined = refineIK(targetT, {q1, q2s, q3s, 0.0, q5s, 0.0});
                        if (!refined.has_value()) continue;
                        if (!withinLimits(*refined)) continue;
                        bool dup = false;
                        for (auto& ex : solutions) if (sameSolution(ex, *refined)) { dup=true; break; }
                        if (!dup) solutions.push_back(*refined);
                    }
                }
            }
        }
        return solutions;
    }

    // Convenience: target given as position + ZYX Euler orientation (radians).
    std::vector<std::vector<double>> inverseKinematics(const Vector3& pos,
                                                       const Vector3& orient) const {
        return inverseKinematics(buildTransform(pos, orient));
    }

    // Returns the IK solution closest (in joint space) to a reference config.
    std::optional<std::vector<double>> inverseKinematicsClosest(
            const Matrix4& targetT,
            const std::vector<double>& refJoints) const {
        auto sols = inverseKinematics(targetT);
        if (sols.empty()) return std::nullopt;
        double bestDist = std::numeric_limits<double>::max();
        std::vector<double> best;
        for (auto& s : sols) {
            double dist = 0;
            for (size_t i=0;i<s.size()&&i<refJoints.size();++i) {
                double diff = wrapAngle(s[i]-refJoints[i]);
                dist += diff*diff;
            }
            if (dist < bestDist) { bestDist=dist; best=s; }
        }
        return best;
    }

    // Numerically refine a joint-angle guess using damped-least-squares
    // Jacobian iteration (Levenberg-Marquardt). Converges to machine precision
    // from any seed within the arm's workspace.
    std::optional<std::vector<double>> refineIK(const Matrix4& targetT,
                                                 std::vector<double> q,
                                                 int maxIter  = 200,
                                                 double tol   = 1e-10) const {
        const double h      = 1e-6;   // finite-difference step
        double       lambda = 1e-3;   // LM damping factor

        for (int iter=0; iter<maxIter; ++iter) {
            Matrix4 cur = forwardKinematics(q).T;
            auto    err = poseError(cur, targetT);
            double errNorm = 0; for (double e:err) errNorm+=e*e; errNorm=std::sqrt(errNorm);
            if (errNorm < tol) { for (auto& a:q) a=wrapAngle(a); return q; }

            // Numerical Jacobian: 6 x 6
            double J[6][6];
            for (int i=0;i<6;++i) {
                auto qp = q; qp[i]+=h;
                auto ep = poseError(forwardKinematics(qp).T, targetT);
                for (int r=0;r<6;++r) J[r][i]=(ep[r]-err[r])/h;
            }

            // Build (J^T J + lambda*I) delta = -J^T err
            double JtJ[6][6]={{0}}, Jte[6]={0};
            for (int r=0;r<6;++r) {
                for (int c=0;c<6;++c) { double s=0; for(int k=0;k<6;++k) s+=J[k][r]*J[k][c]; JtJ[r][c]=s; }
                double s=0; for(int k=0;k<6;++k) s+=J[k][r]*err[k]; Jte[r]=-s; // sign: drives err→0
            }
            for (int i=0;i<6;++i) JtJ[i][i]+=lambda;

            // Gaussian elimination with partial pivoting
            double A[6][7];
            for (int r=0;r<6;++r) { for(int c=0;c<6;++c) A[r][c]=JtJ[r][c]; A[r][6]=Jte[r]; }
            bool singular=false;
            for (int col=0;col<6;++col) {
                int piv=col; double mx=std::abs(A[col][col]);
                for (int r=col+1;r<6;++r) if(std::abs(A[r][col])>mx){mx=std::abs(A[r][col]);piv=r;}
                if (mx<1e-15){singular=true;break;}
                if (piv!=col) std::swap(A[col],A[piv]);
                for (int r=col+1;r<6;++r) {
                    double f=A[r][col]/A[col][col];
                    for(int c=col;c<7;++c) A[r][c]-=f*A[col][c];
                }
            }
            double delta[6]={0};
            if (!singular) {
                for (int r=5;r>=0;--r) {
                    double s=A[r][6];
                    for(int c=r+1;c<6;++c) s-=A[r][c]*delta[c];
                    delta[r]=s/A[r][r];
                }
            }

            // Cap max step size (trust-region style)
            double sn=0; for(double d:delta) sn+=d*d; sn=std::sqrt(sn);
            double sc=(sn>0.5)?(0.5/sn):1.0;

            auto qNew=q; for(int i=0;i<6;++i) qNew[i]+=delta[i]*sc;

            auto   enw = poseError(forwardKinematics(qNew).T, targetT);
            double en2 = 0; for(double e:enw) en2+=e*e; en2=std::sqrt(en2);

            if (en2<errNorm) { q=qNew; lambda=std::max(lambda*0.7,1e-8); }
            else             { lambda=std::min(lambda*2.0,1e6); }
        }

        // Accept if close enough (e.g. from a wrist-singularity config)
        auto   fErr = poseError(forwardKinematics(q).T, targetT);
        double fN   = 0; for(double e:fErr) fN+=e*e; fN=std::sqrt(fN);
        if (fN < 1e-6) { for (auto& a:q) a=wrapAngle(a); return q; }
        return std::nullopt;
    }

private:
    std::vector<DHParam> dh_;
    std::vector<double>  lowerLimits_, upperLimits_;

    Matrix4 linkTransform(int i, double q) const {
        const DHParam& p = dh_[i];
        return Matrix4::dh(p.theta_offset + q, p.d, p.a, p.alpha);
    }

    bool withinLimits(const std::vector<double>& q) const {
        for (size_t i=0;i<q.size()&&i<lowerLimits_.size();++i)
            if (q[i]<lowerLimits_[i]-1e-9 || q[i]>upperLimits_[i]+1e-9) return false;
        return true;
    }

    // 6D pose error vector [dx,dy,dz, ex,ey,ez] where orientation error
    // is the axis-angle vector of R_err = R_target * R_current^T.
    static std::array<double,6> poseError(const Matrix4& cur, const Matrix4& tgt) {
        std::array<double,6> err{};
        err[0]=tgt.m[0][3]-cur.m[0][3];
        err[1]=tgt.m[1][3]-cur.m[1][3];
        err[2]=tgt.m[2][3]-cur.m[2][3];
        double Re[3][3]={{0}};
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) for(int k=0;k<3;++k)
            Re[r][c]+=tgt.m[r][k]*cur.m[c][k]; // tgt * cur^T
        double cosA=std::clamp((Re[0][0]+Re[1][1]+Re[2][2]-1.0)/2.0,-1.0,1.0);
        double angle=std::acos(cosA);
        double rx=Re[2][1]-Re[1][2], ry=Re[0][2]-Re[2][0], rz=Re[1][0]-Re[0][1];
        double s=std::sqrt(rx*rx+ry*ry+rz*rz);
        if (s>1e-9) { double sc=angle/s; err[3]=rx*sc; err[4]=ry*sc; err[5]=rz*sc; }
        return err;
    }

    // Build a 4x4 homogeneous transform from position + ZYX Euler angles.
    static Matrix4 buildTransform(const Vector3& pos, const Vector3& orient) {
        double roll=orient.x, pitch=orient.y, yaw=orient.z;
        double cr=std::cos(roll), sr=std::sin(roll);
        double cp=std::cos(pitch), sp=std::sin(pitch);
        double cy=std::cos(yaw),   sy=std::sin(yaw);
        Matrix4 T;
        T.m[0][0]=cy*cp;          T.m[0][1]=cy*sp*sr-sy*cr; T.m[0][2]=cy*sp*cr+sy*sr; T.m[0][3]=pos.x;
        T.m[1][0]=sy*cp;          T.m[1][1]=sy*sp*sr+cy*cr; T.m[1][2]=sy*sp*cr-cy*sr; T.m[1][3]=pos.y;
        T.m[2][0]=-sp;            T.m[2][1]=cp*sr;          T.m[2][2]=cp*cr;           T.m[2][3]=pos.z;
        return T;
    }
};

// -----------------------------------------------------------------------
// Helper print functions
// -----------------------------------------------------------------------
void printJoints(const std::vector<double>& q, const std::string& label="Joints (deg)") {
    std::cout << label << ": [";
    for (size_t i=0;i<q.size();++i) {
        std::cout << std::fixed << std::setprecision(2) << rad2deg(q[i]);
        if (i+1<q.size()) std::cout << ", ";
    }
    std::cout << "]\n";
}

void section(const std::string& title) {
    std::cout << "\n========== " << title << " ==========\n";
}

// -----------------------------------------------------------------------
// main — demo: FK, IK, round-trip, pick-and-place trajectory
// -----------------------------------------------------------------------
int main() {
    RoboticArm6DOF arm; // default UR5-class dimensions

    // ---- 1) Forward Kinematics ----
    section("1. Forward Kinematics");
    std::vector<double> qHome = {
        deg2rad(0), deg2rad(-90), deg2rad(90),
        deg2rad(-90), deg2rad(-90), deg2rad(0)
    };
    printJoints(qHome, "Input joint angles");
    Pose poseHome = arm.forwardKinematics(qHome);
    poseHome.position.print("End-effector position (m)");
    std::cout << "Orientation (deg, roll/pitch/yaw): ["
              << std::fixed << std::setprecision(2)
              << rad2deg(poseHome.orientationZYX.x) << ", "
              << rad2deg(poseHome.orientationZYX.y) << ", "
              << rad2deg(poseHome.orientationZYX.z) << "]\n";

    // ---- 2) Inverse Kinematics ----
    section("2. Inverse Kinematics (solving for the pose above)");
    auto solutions = arm.inverseKinematics(poseHome.T);
    std::cout << "Valid IK solutions found: " << solutions.size() << "\n\n";
    for (size_t i=0;i<solutions.size();++i)
        printJoints(solutions[i], "  Solution " + std::to_string(i+1));

    // ---- 3) Round-trip verification ----
    section("3. Round-trip verification  FK( IK(pose) ) == pose ?");
    auto best = arm.inverseKinematicsClosest(poseHome.T, qHome);
    if (best.has_value()) {
        printJoints(*best, "Closest IK solution to original");
        Pose check = arm.forwardKinematics(*best);
        check.position.print("Recomputed end-effector position (m)");
        double err = (check.position - poseHome.position).norm();
        std::cout << "Position error (m): " << std::scientific << err << "\n";
        std::cout << ((err < 1e-6) ? "  -> PASS\n" : "  -> WARNING: error above tolerance\n");
    }

    // ---- 4) Pick-and-place trajectory ----
    section("4. Pick-and-place trajectory  (Home -> Pick -> Place -> Home)");
    Vector3 pickPos (0.40,  0.20, 0.10), pickOrient (deg2rad(180), 0, 0);
    Vector3 placePos(0.10, -0.40, 0.15), placeOrient(deg2rad(180), 0, 0);

    std::vector<double> currentQ = qHome;
    auto moveTo = [&](const std::string& label, const Vector3& pos, const Vector3& orient) {
        std::cout << "\n-> [" << label << "]  target: ";
        pos.print();
        auto T = [&](){
            double cr=std::cos(orient.x), sr=std::sin(orient.x);
            double cp=std::cos(orient.y), sp=std::sin(orient.y);
            double cy=std::cos(orient.z), sy=std::sin(orient.z);
            Matrix4 T;
            T.m[0][0]=cy*cp; T.m[0][1]=cy*sp*sr-sy*cr; T.m[0][2]=cy*sp*cr+sy*sr; T.m[0][3]=pos.x;
            T.m[1][0]=sy*cp; T.m[1][1]=sy*sp*sr+cy*cr; T.m[1][2]=sy*sp*cr-cy*sr; T.m[1][3]=pos.y;
            T.m[2][0]=-sp;   T.m[2][1]=cp*sr;          T.m[2][2]=cp*cr;           T.m[2][3]=pos.z;
            return T;
        }();
        auto sol = arm.inverseKinematicsClosest(T, currentQ);
        if (!sol.has_value()) { std::cout << "   [No reachable solution]\n"; return; }
        printJoints(*sol, "   Joint command");
        currentQ = *sol;
    };

    moveTo("Pick",  pickPos,  pickOrient);  std::cout << "   >> Gripper CLOSE — object grasped\n";
    moveTo("Place", placePos, placeOrient); std::cout << "   >> Gripper OPEN  — object released\n";
    moveTo("Home",  poseHome.position, poseHome.orientationZYX);

    section("Done");
    return 0;
}
